// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "http_client.h"

namespace openvino_audacity
{
#if defined(_WIN32)
std::unique_ptr<HttpClient> makeWinHttpClient(); // http_winhttp.cpp
#endif
// Future: std::unique_ptr<HttpClient> makeCurlClient(); // http_curl.cpp, for Linux and macOS

std::unique_ptr<HttpClient> makeHttpClient()
{
#if defined(_WIN32)
   return makeWinHttpClient();
#else
   return nullptr;
#endif
}
} // namespace openvino_audacity
