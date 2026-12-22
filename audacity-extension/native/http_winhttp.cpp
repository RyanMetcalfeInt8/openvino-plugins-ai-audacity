// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// WinHTTP backend for HttpClient (Windows only). See http_client.h for the contract.

#include "http_client.h"

#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace openvino_audacity
{
namespace
{
constexpr DWORD RESOLVE_TIMEOUT_MS = 30000;
constexpr DWORD CONNECT_TIMEOUT_MS = 30000;
constexpr DWORD SEND_TIMEOUT_MS = 30000;
constexpr DWORD RECEIVE_TIMEOUT_MS = 60000; // also detects a stalled transfer
constexpr size_t CHUNK_SIZE = 64 * 1024;

#ifndef WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2
#define WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 0x00000800
#endif
#ifndef WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3
#define WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3 0x00002000
#endif

class Handle
{
 public:
   explicit Handle(HINTERNET handle = nullptr) : mHandle(handle) {}
   ~Handle()
   {
      if (mHandle)
      {
         WinHttpCloseHandle(mHandle);
      }
   }
   Handle(const Handle &) = delete;
   Handle &operator=(const Handle &) = delete;
   Handle(Handle &&other) noexcept : mHandle(other.mHandle) { other.mHandle = nullptr; }
   Handle &operator=(Handle &&other) noexcept
   {
      if (this != &other)
      {
         if (mHandle)
         {
            WinHttpCloseHandle(mHandle);
         }
         mHandle = other.mHandle;
         other.mHandle = nullptr;
      }
      return *this;
   }
   operator HINTERNET() const { return mHandle; }
   explicit operator bool() const { return mHandle != nullptr; }

 private:
   HINTERNET mHandle;
};

std::wstring widen(const std::string &text)
{
   if (text.empty())
   {
      return {};
   }
   const int count = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
   std::wstring result(static_cast<size_t>(count), L'\0');
   MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), count);
   return result;
}

std::string narrow(const std::wstring &text)
{
   if (text.empty())
   {
      return {};
   }
   const int count =
      WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
   std::string result(static_cast<size_t>(count), '\0');
   WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), count, nullptr, nullptr);
   return result;
}

std::string describeError(const char *what, DWORD code)
{
   wchar_t *buffer = nullptr;
   const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_FROM_HMODULE |
                       FORMAT_MESSAGE_IGNORE_INSERTS;
   const DWORD length = FormatMessageW(flags, GetModuleHandleW(L"winhttp.dll"), code, 0,
                                       reinterpret_cast<LPWSTR>(&buffer), 0, nullptr);
   std::string message = length ? narrow(std::wstring(buffer, length)) : std::string{};
   if (buffer)
   {
      LocalFree(buffer);
   }
   while (!message.empty() && (message.back() == '\r' || message.back() == '\n' || message.back() == ' '))
   {
      message.pop_back();
   }
   return std::string(what) + " failed (error " + std::to_string(code) + (message.empty() ? "" : ": " + message) + ")";
}

// Errors that usually go away if tried again later.
bool isTransientNetworkError(DWORD code)
{
   switch (code)
   {
   case ERROR_WINHTTP_TIMEOUT:
   case ERROR_WINHTTP_CANNOT_CONNECT:
   case ERROR_WINHTTP_CONNECTION_ERROR:
   case ERROR_WINHTTP_NAME_NOT_RESOLVED:
   case ERROR_WINHTTP_RESEND_REQUEST:
      return true;
   default: // including certificate failures (ERROR_WINHTTP_SECURE_FAILURE), which trying again won't fix
      return false;
   }
}

std::string environment(const char *name)
{
   char *value = nullptr;
   size_t length = 0;
   std::string result;
   if (_dupenv_s(&value, &length, name) == 0 && value)
   {
      result = value;
   }
   std::free(value);
   return result;
}

std::string lower(std::string text)
{
   std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
   return text;
}

// NO_PROXY: comma separated host names / domain suffixes, or "*".
bool bypassedByEnvironment(const std::string &host)
{
   std::string list = environment("NO_PROXY");
   if (list.empty())
   {
      list = environment("no_proxy");
   }
   const std::string target = lower(host);
   size_t start = 0;
   while (start <= list.size())
   {
      size_t end = list.find(',', start);
      if (end == std::string::npos)
      {
         end = list.size();
      }
      std::string entry = lower(list.substr(start, end - start));
      const size_t first = entry.find_first_not_of(" \t");
      entry = first == std::string::npos ? std::string{} : entry.substr(first, entry.find_last_not_of(" \t") - first + 1);
      start = end + 1;
      if (entry.empty())
      {
         continue;
      }
      if (entry == "*")
      {
         return true;
      }
      if (entry.front() == '.')
      {
         entry.erase(0, 1);
      }
      if (target == entry || (target.size() > entry.size() && target.compare(target.size() - entry.size(), entry.size(), entry) == 0 &&
                              target[target.size() - entry.size() - 1] == '.'))
      {
         return true;
      }
   }
   return false;
}

// HTTPS_PROXY=http://host:port (credentials in the URL are not supported). Returns "host:port" or empty.
std::wstring proxyFromEnvironment()
{
   std::string value = environment("HTTPS_PROXY");
   if (value.empty())
   {
      value = environment("https_proxy");
   }
   if (value.empty())
   {
      return {};
   }
   const size_t scheme = value.find("://");
   if (scheme != std::string::npos)
   {
      value.erase(0, scheme + 3);
   }
   const size_t slash = value.find('/');
   if (slash != std::string::npos)
   {
      value.erase(slash);
   }
   if (value.find('@') != std::string::npos)
   {
      return {}; // embedded credentials: leave it to the system settings
   }
   return widen(value);
}

class WinHttpClient final : public HttpClient
{
 public:
   WinHttpClient()
   {
      const wchar_t *agent = L"OpenVINO-Audacity-Extension/1.0";
      mSession = Handle(WinHttpOpen(agent, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                    WINHTTP_NO_PROXY_BYPASS, 0));
      if (!mSession)
      {
         // Older than Windows 8.1: fall back to the machine-wide WinHTTP proxy configuration.
         mSession = Handle(WinHttpOpen(agent, WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME,
                                       WINHTTP_NO_PROXY_BYPASS, 0));
      }
      if (mSession)
      {
         WinHttpSetTimeouts(mSession, static_cast<int>(RESOLVE_TIMEOUT_MS), static_cast<int>(CONNECT_TIMEOUT_MS),
                            static_cast<int>(SEND_TIMEOUT_MS), static_cast<int>(RECEIVE_TIMEOUT_MS));
         DWORD protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
         if (!WinHttpSetOption(mSession, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols)))
         {
            protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2; // OS without TLS 1.3
            WinHttpSetOption(mSession, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols));
         }
      }
   }

   HttpResult download(const HttpDownload &request, const HttpProgress &progress) override
   {
      HttpResult result;
      if (!mSession)
      {
         result.error = "The Windows HTTP service could not be initialised";
         return result;
      }
      if (request.url.compare(0, 8, "https://") != 0)
      {
         result.error = "Only https:// URLs are supported";
         return result;
      }

      const std::wstring url = widen(request.url);
      URL_COMPONENTS parts{};
      parts.dwStructSize = sizeof(parts);
      parts.dwSchemeLength = parts.dwHostNameLength = parts.dwUrlPathLength = parts.dwExtraInfoLength =
         static_cast<DWORD>(-1);
      if (!WinHttpCrackUrl(url.c_str(), static_cast<DWORD>(url.size()), 0, &parts))
      {
         result.error = describeError("Parsing the URL", GetLastError());
         return result;
      }
      const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
      const std::wstring target = std::wstring(parts.lpszUrlPath, parts.dwUrlPathLength) +
                                  std::wstring(parts.lpszExtraInfo, parts.dwExtraInfoLength);

      Handle connection(WinHttpConnect(mSession, host.c_str(), parts.nPort, 0));
      if (!connection)
      {
         result.error = describeError("Connecting", GetLastError());
         result.retryable = true;
         return result;
      }
      Handle http(WinHttpOpenRequest(connection, L"GET", target.c_str(), nullptr, WINHTTP_NO_REFERER,
                                     WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE));
      if (!http)
      {
         result.error = describeError("Creating the request", GetLastError());
         return result;
      }

      configureProxy(http, host);

      std::wstring headers = L"Accept-Encoding: identity\r\n";
      if (request.resumeFrom > 0)
      {
         headers += L"Range: bytes=" + std::to_wstring(request.resumeFrom) + L"-\r\n";
      }

      DWORD status = 0;
      if (!sendAndReceive(http, headers, status, result))
      {
         return result;
      }

      result.status = static_cast<int>(status);
      if (status != 200 && status != 206)
      {
         result.error = "HTTP " + std::to_string(status);
         result.retryable = status == 408 || status == 429 || status >= 500;
         return result;
      }

      // Work out where in the file this response starts, and how big the whole file is.
      std::uint64_t offset = 0;
      std::uint64_t total = 0;
      const std::string contentLength = queryString(http, WINHTTP_QUERY_CONTENT_LENGTH);
      const std::string contentRange = queryString(http, WINHTTP_QUERY_CONTENT_RANGE);
      if (status == 206)
      {
         // "bytes <first>-<last>/<total>"
         const size_t space = contentRange.find(' ');
         const size_t dash = contentRange.find('-');
         const size_t slash = contentRange.find('/');
         if (space == std::string::npos || dash == std::string::npos || slash == std::string::npos)
         {
            result.error = "The server sent a malformed Content-Range";
            return result;
         }
         offset = parseNumber(contentRange.substr(space + 1, dash - space - 1));
         total = parseNumber(contentRange.substr(slash + 1));
         if (offset != request.resumeFrom)
         {
            result.error = "The server resumed at an unexpected position";
            return result;
         }
      }
      else
      {
         total = parseNumber(contentLength);
      }

      std::error_code directoryError;
      std::filesystem::create_directories(request.file.parent_path(), directoryError);
      std::ofstream file(request.file, std::ios::binary | (status == 206 ? std::ios::app : std::ios::trunc));
      if (!file)
      {
         result.error = "Could not open " + request.file.string() + " for writing";
         return result;
      }

      std::uint64_t received = offset;
      std::vector<char> buffer(CHUNK_SIZE);
      for (;;)
      {
         DWORD available = 0;
         if (!WinHttpQueryDataAvailable(http, &available))
         {
            const DWORD code = GetLastError();
            result.error = describeError("Receiving data", code);
            result.retryable = isTransientNetworkError(code);
            break;
         }
         if (available == 0)
         {
            break; // end of the body
         }

         DWORD toRead = std::min<DWORD>(available, static_cast<DWORD>(buffer.size()));
         DWORD read = 0;
         if (!WinHttpReadData(http, buffer.data(), toRead, &read))
         {
            const DWORD code = GetLastError();
            result.error = describeError("Receiving data", code);
            result.retryable = isTransientNetworkError(code);
            break;
         }
         if (read == 0)
         {
            break;
         }
         file.write(buffer.data(), read);
         if (!file)
         {
            result.error = "Could not write to " + request.file.string() + " (disk full?)";
            break;
         }
         received += read;
         if (progress && !progress(received, total))
         {
            result.cancelled = true;
            break;
         }
      }
      file.flush();
      if (!file && result.error.empty())
      {
         result.error = "Could not write to " + request.file.string() + " (disk full?)";
      }
      file.close();
      result.fileSize = received;

      if (result.error.empty() && !result.cancelled && total != 0 && received != total)
      {
         result.error = "The connection closed before the whole file arrived";
         result.retryable = true;
      }
      return result;
   }

 private:
   // Per-request proxy: an explicit HTTPS_PROXY environment variable wins, then a manually configured system
   // proxy. Automatic detection (WPAD / PAC) is handled by the session itself.
   void configureProxy(HINTERNET request, const std::wstring &host)
   {
      const std::wstring fromEnvironment = proxyFromEnvironment();
      if (!fromEnvironment.empty())
      {
         if (bypassedByEnvironment(narrow(host)))
         {
            WINHTTP_PROXY_INFO direct{};
            direct.dwAccessType = WINHTTP_ACCESS_TYPE_NO_PROXY;
            WinHttpSetOption(request, WINHTTP_OPTION_PROXY, &direct, sizeof(direct));
            return;
         }
         std::wstring proxy = fromEnvironment;
         WINHTTP_PROXY_INFO info{};
         info.dwAccessType = WINHTTP_ACCESS_TYPE_NAMED_PROXY;
         info.lpszProxy = proxy.data();
         WinHttpSetOption(request, WINHTTP_OPTION_PROXY, &info, sizeof(info));
         return;
      }

      WINHTTP_CURRENT_USER_IE_PROXY_CONFIG ie{};
      if (WinHttpGetIEProxyConfigForCurrentUser(&ie))
      {
         if (!ie.fAutoDetect && !ie.lpszAutoConfigUrl && ie.lpszProxy)
         {
            WINHTTP_PROXY_INFO info{};
            info.dwAccessType = WINHTTP_ACCESS_TYPE_NAMED_PROXY;
            info.lpszProxy = ie.lpszProxy;
            info.lpszProxyBypass = ie.lpszProxyBypass;
            WinHttpSetOption(request, WINHTTP_OPTION_PROXY, &info, sizeof(info));
         }
         if (ie.lpszProxy)
         {
            GlobalFree(ie.lpszProxy);
         }
         if (ie.lpszProxyBypass)
         {
            GlobalFree(ie.lpszProxyBypass);
         }
         if (ie.lpszAutoConfigUrl)
         {
            GlobalFree(ie.lpszAutoConfigUrl);
         }
      }
   }

   // Sends the request and waits for the response headers. If a proxy asks for authentication, signs in with the
   // current Windows user (Negotiate / NTLM), as a browser would.
   bool sendAndReceive(HINTERNET request, const std::wstring &headers, DWORD &status, HttpResult &result)
   {
      for (int attempt = 0; attempt < 4; ++attempt)
      {
         if (!WinHttpSendRequest(request, headers.c_str(), static_cast<DWORD>(headers.size()), WINHTTP_NO_REQUEST_DATA, 0,
                                 0, 0) ||
             !WinHttpReceiveResponse(request, nullptr))
         {
            const DWORD code = GetLastError();
            result.error = describeError("Contacting the server", code);
            result.retryable = isTransientNetworkError(code);
            return false;
         }
         status = queryStatus(request);
         if (status != HTTP_STATUS_PROXY_AUTH_REQ)
         {
            return true;
         }

         DWORD supported = 0;
         DWORD first = 0;
         DWORD authTarget = 0;
         if (!WinHttpQueryAuthSchemes(request, &supported, &first, &authTarget))
         {
            return true; // report the 407 as is
         }
         DWORD scheme = 0;
         if (supported & WINHTTP_AUTH_SCHEME_NEGOTIATE)
         {
            scheme = WINHTTP_AUTH_SCHEME_NEGOTIATE;
         }
         else if (supported & WINHTTP_AUTH_SCHEME_NTLM)
         {
            scheme = WINHTTP_AUTH_SCHEME_NTLM;
         }
         else
         {
            return true;
         }
         if (!WinHttpSetCredentials(request, WINHTTP_AUTH_TARGET_PROXY, scheme, nullptr, nullptr, nullptr))
         {
            return true;
         }
      }
      return true;
   }

   static DWORD queryStatus(HINTERNET request)
   {
      DWORD status = 0;
      DWORD size = sizeof(status);
      WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                          &status, &size, WINHTTP_NO_HEADER_INDEX);
      return status;
   }

   static std::string queryString(HINTERNET request, DWORD header)
   {
      DWORD size = 0;
      WinHttpQueryHeaders(request, header, WINHTTP_HEADER_NAME_BY_INDEX, WINHTTP_NO_OUTPUT_BUFFER, &size,
                          WINHTTP_NO_HEADER_INDEX);
      if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || size == 0)
      {
         return {};
      }
      std::wstring value(size / sizeof(wchar_t), L'\0');
      if (!WinHttpQueryHeaders(request, header, WINHTTP_HEADER_NAME_BY_INDEX, value.data(), &size,
                               WINHTTP_NO_HEADER_INDEX))
      {
         return {};
      }
      value.resize(size / sizeof(wchar_t));
      return narrow(value);
   }

   static std::uint64_t parseNumber(const std::string &text)
   {
      std::uint64_t value = 0;
      for (char c : text)
      {
         if (c >= '0' && c <= '9')
         {
            value = value * 10 + static_cast<std::uint64_t>(c - '0');
         }
         else if (value != 0 || c != ' ')
         {
            break;
         }
      }
      return value;
   }

   Handle mSession;
};
} // namespace

std::unique_ptr<HttpClient> makeWinHttpClient()
{
   return std::make_unique<WinHttpClient>();
}
} // namespace openvino_audacity
