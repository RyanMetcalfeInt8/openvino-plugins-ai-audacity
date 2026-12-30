// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "http_client.h"
#include "model_store.h"

namespace ov_models
{
struct InstallProgress
{
   std::uint64_t bytesDone = 0;  // bytes fetched so far, over all files of this install
   std::uint64_t bytesTotal = 0; // bytes to fetch in total (never less than bytesDone)
   std::string currentFile;      // path relative to the model root
   std::size_t fileIndex = 0;    // 1-based index of the file in progress
   std::size_t fileCount = 0;    // files that need fetching
};

// Return false to cancel. Downloaded parts are kept, so the next install() continues where this one stopped.
using InstallProgressFn = std::function<bool(const InstallProgress &)>;

enum class InstallStatus
{
   Installed, // every file of the model is in place (also the result when nothing needed fetching)
   Cancelled,
   Failed,
};

struct InstallResult
{
   InstallStatus status = InstallStatus::Failed;
   std::string error; // set when Failed
};

struct InstallOptions
{
   unsigned maxAttempts = 3;    // per file, counting the first try
   unsigned retryDelayMs = 1000; // pause before a retry, multiplied by the attempt number
   bool allowUnverified = false; // accept files for which the manifest has no SHA-256
   bool verifyExisting = false;  // also hash files that are already in place (slow for big models)
   std::uint64_t reserveBytes = 64ull * 1024 * 1024; // free disk space to keep beyond the download itself
};

// Fetches the files of a model from the URLs in the download manifest and puts them where the catalog expects them:
// <model root>/<relative_path>/<file>.
//
//  * Files that are already complete are skipped, so installing a partly installed model only fetches what's missing.
//  * Each file is downloaded to <model root>/.downloads/<relative_path>/<file>.part and resumed if that file exists
//    (after a cancel, a network drop, or a restart).
//  * A file is moved to its final place only after its size and SHA-256 match the manifest, so a half-downloaded or
//    corrupt file can never look installed. The catalog treats a model as installed only when ALL of its files are
//    there, which makes the whole install effectively all-or-nothing.
//  * Transient network errors are retried; bad checksums restart that file once per remaining attempt.
//
// Blocking. Run it on a worker thread (the extension's job system does).
class ModelDownloader
{
 public:
   explicit ModelDownloader(HttpClient &http, InstallOptions options = {});

   // Installs a manifest model, including the files of its dependencies.
   InstallResult install(const model_download_manifest::ModelInfo &model, std::string_view root,
                         const InstallProgressFn &progress = {});

   // Installs explicit manifest entries (dependencies first). The overload above uses this.
   InstallResult install(const std::vector<const model_download_manifest::ModelInfo *> &parts, std::string_view root,
                         const InstallProgressFn &progress = {});

 private:
   HttpClient &mHttp;
   InstallOptions mOptions;
};
} // namespace ov_models
