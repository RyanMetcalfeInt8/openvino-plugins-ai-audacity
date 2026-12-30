// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace ov_models
{
// The only thing the model downloader needs from the network layer: fetch one HTTPS URL into a file,
// optionally continuing a partial download. Backends (WinHTTP today, libcurl later) implement just this.
//
// Contract every backend must follow:
//  * Only https:// URLs are accepted. Anything else fails without touching the network.
//  * Redirects are followed (Hugging Face redirects file downloads to a CDN).
//  * System proxy settings and the system certificate store are honoured. Certificate errors are never ignored.
//  * resumeFrom > 0 sends "Range: bytes=<resumeFrom>-".
//      - 206: the response is appended to the file, which must already contain exactly resumeFrom bytes.
//      - 200: the server ignored the range; the file is truncated and rewritten from the start.
//      - 416: nothing is written; the result has status 416 so the caller can decide (usually: start over).
//  * Missing parent folders of the file are created.
//  * Progress is reported after every chunk written. Returning false from the progress callback cancels the
//    transfer; the bytes already written stay in the file so the download can be resumed later.
struct HttpDownload
{
   std::string url;
   std::filesystem::path file;
   std::uint64_t resumeFrom = 0;
};

// received: bytes now in the file (including any resumed part). total: the full size of the file, or 0 if unknown.
using HttpProgress = std::function<bool(std::uint64_t received, std::uint64_t total)>;

struct HttpResult
{
   int status = 0;                // final HTTP status, 0 if no response was received
   std::uint64_t fileSize = 0;    // bytes in the file when the transfer ended
   bool cancelled = false;        // the progress callback asked to stop
   bool retryable = false;        // worth trying again: network error, timeout, 408/429/5xx, connection cut short
   std::string error;             // empty on success

   bool ok() const
   {
      return error.empty() && !cancelled && (status == 200 || status == 206);
   }
};

class HttpClient
{
 public:
   virtual ~HttpClient() = default;

   // Never throws for network problems; those are reported in the result.
   virtual HttpResult download(const HttpDownload &request, const HttpProgress &progress) = 0;
};

// The HTTP backend for this platform, or nullptr if the build has none.
std::unique_ptr<HttpClient> makeHttpClient();

// Whether this build has an HTTP backend at all (makeHttpClient() won't return nullptr for that reason).
bool httpBackendAvailable();
} // namespace ov_models
