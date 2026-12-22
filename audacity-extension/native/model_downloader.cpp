// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "model_downloader.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <system_error>
#include <thread>

#include "sha256.h"

namespace openvino_audacity
{
namespace
{
namespace manifest = model_download_manifest;
namespace fs = std::filesystem;

constexpr const char *STAGING_FOLDER = ".downloads";

struct Task
{
   std::string name;       // relative to the model root, for messages and progress
   std::string url;
   fs::path finalPath;
   fs::path partPath;
   std::string sha256;     // lowercase hex, empty if the manifest has none
   std::uint64_t size = 0; // 0 = unknown
};

enum class FileOutcome
{
   Done,
   Cancelled,
   Failed,
};

std::string lower(std::string text)
{
   std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
   return text;
}

fs::path pathFromUtf8(std::string_view text)
{
   return fs::u8path(std::string(text));
}

std::uint64_t fileSizeOrZero(const fs::path &path)
{
   std::error_code error;
   const auto size = fs::file_size(path, error);
   return error ? 0 : static_cast<std::uint64_t>(size);
}

bool isCompleteFile(const fs::path &path, std::uint64_t expectedSize)
{
   std::error_code error;
   if (!fs::is_regular_file(path, error) || error)
   {
      return false;
   }
   return expectedSize == 0 || fileSizeOrZero(path) == expectedSize;
}

std::string megabytes(std::uint64_t bytes)
{
   return std::to_string((bytes + (1ull << 20) - 1) >> 20) + " MB";
}

// Removes the empty folders left under <root>/.downloads once everything has been moved into place.
void cleanStaging(const fs::path &stagingRoot)
{
   std::error_code error;
   if (!fs::is_directory(stagingRoot, error))
   {
      return;
   }
   std::vector<fs::path> folders;
   for (fs::recursive_directory_iterator it(stagingRoot, error), end; !error && it != end; it.increment(error))
   {
      if (it->is_directory(error))
      {
         folders.push_back(it->path());
      }
   }
   // Deepest first, so a folder is empty by the time we look at its parent.
   std::sort(folders.begin(), folders.end(), [](const fs::path &a, const fs::path &b) { return a.string().size() > b.string().size(); });
   for (const auto &folder : folders)
   {
      fs::remove(folder, error); // only succeeds if empty
   }
   fs::remove(stagingRoot, error);
}

class Installation
{
 public:
   Installation(HttpClient &http, const InstallOptions &options, const InstallProgressFn &progress)
      : mHttp(http), mOptions(options), mProgress(progress)
   {
   }

   InstallResult run(const std::vector<const manifest::ModelInfo *> &parts, std::string_view root)
   {
      const fs::path rootPath = pathFromUtf8(root);
      if (root.empty())
      {
         return failed("The model folder is not set");
      }

      // Work out what needs fetching.
      for (const auto *part : parts)
      {
         if (!part)
         {
            return failed("Unknown model dependency");
         }
         const fs::path partFolder = pathFromUtf8(part->relative_path);
         // Files of a part whose revision stamp is missing or differs are checked by checksum even if their size is
         // right: that is how an update keeps the files that did not change, and how files without a stamp (copied
         // by hand, or from before stamps existed) are adopted.
         const bool verifyPart = mOptions.verifyExisting || !revisionCurrent(*part, root);
         for (std::size_t index = 0; index < part->file_count; ++index)
         {
            const manifest::ModelFileInfo &file = part->files[index];
            Task task;
            task.name = std::string(part->relative_path) + "/" + file.name;
            task.finalPath = rootPath / partFolder / pathFromUtf8(file.name);
            task.partPath = rootPath / STAGING_FOLDER / partFolder / pathFromUtf8(std::string(file.name) + ".part");
            task.sha256 = lower(file.expected_sha256 ? file.expected_sha256 : "");
            task.size = file.expected_size;
            task.url = std::string(part->base_url) + file.name + part->post_url;

            if (isCompleteFile(task.finalPath, task.size))
            {
               if (!verifyPart || task.sha256.empty() || sha256File(task.finalPath) == task.sha256)
               {
                  continue;
               }
               std::error_code ignored;
               fs::remove(task.finalPath, ignored); // damaged: fetch it again
            }

            if (std::string_view(part->base_url).empty())
            {
               return failed("There is no download source for " + std::string(part->model_name) +
                             "; install its files manually into " + (rootPath / partFolder).string());
            }
            if (task.sha256.empty() && !mOptions.allowUnverified)
            {
               return failed("The download manifest has no checksum for " + task.name + ", so it won't be downloaded");
            }
            mTasks.push_back(std::move(task));
         }
      }
      if (mTasks.empty())
      {
         return stamp(parts, root);
      }

      // Disk space for what's left to download.
      std::uint64_t remaining = 0;
      for (const auto &task : mTasks)
      {
         mBytesTotal += task.size;
         const std::uint64_t have = std::min(fileSizeOrZero(task.partPath), task.size);
         remaining += task.size - have;
      }
      std::error_code error;
      fs::create_directories(rootPath, error);
      const auto space = fs::space(rootPath, error);
      if (!error && space.available < remaining + mOptions.reserveBytes)
      {
         return failed("Not enough free disk space: " + megabytes(remaining + mOptions.reserveBytes) + " needed, " +
                       megabytes(space.available) + " available");
      }

      if (!report(0))
      {
         return {InstallStatus::Cancelled, {}};
      }
      for (std::size_t index = 0; index < mTasks.size(); ++index)
      {
         mIndex = index;
         std::string message;
         switch (fetch(mTasks[index], message))
         {
         case FileOutcome::Done:
            mBytesDone += std::max<std::uint64_t>(mTasks[index].size, fileSizeOrZero(mTasks[index].finalPath));
            break;
         case FileOutcome::Cancelled:
            return {InstallStatus::Cancelled, {}};
         case FileOutcome::Failed:
            return failed(std::move(message));
         }
      }
      cleanStaging(rootPath / STAGING_FOLDER);
      return stamp(parts, root);
   }

 private:
   // Records the revision of every part, now that all of its files are in place and verified.
   static InstallResult stamp(const std::vector<const manifest::ModelInfo *> &parts, std::string_view root)
   {
      for (const auto *part : parts)
      {
         const std::string error = writeRevisionStamp(*part, root);
         if (!error.empty())
         {
            return failed(error);
         }
      }
      return {InstallStatus::Installed, {}};
   }

   static InstallResult failed(std::string message)
   {
      return {InstallStatus::Failed, std::move(message)};
   }

   // Tells the caller how far we are. Returns false if they want to cancel.
   bool report(std::uint64_t currentFileBytes)
   {
      if (!mProgress)
      {
         return true;
      }
      InstallProgress progress;
      progress.bytesDone = mBytesDone + currentFileBytes;
      progress.bytesTotal = std::max(mBytesTotal, progress.bytesDone);
      progress.currentFile = mIndex < mTasks.size() ? mTasks[mIndex].name : std::string{};
      progress.fileIndex = mIndex + 1;
      progress.fileCount = mTasks.size();
      return mProgress(progress);
   }

   // Waits before a retry, staying responsive to cancel. Returns false if cancelled.
   bool pause(unsigned milliseconds, std::uint64_t currentFileBytes)
   {
      auto left = std::chrono::milliseconds(milliseconds);
      while (left.count() > 0)
      {
         const auto slice = std::min(left, std::chrono::milliseconds(100));
         std::this_thread::sleep_for(slice);
         left -= slice;
         if (!report(currentFileBytes))
         {
            return false;
         }
      }
      return true;
   }

   FileOutcome fetch(const Task &task, std::string &message)
   {
      std::error_code error;
      std::string lastError = "Download failed";

      for (unsigned attempt = 1; attempt <= std::max(1u, mOptions.maxAttempts); ++attempt)
      {
         if (attempt > 1 && !pause(mOptions.retryDelayMs * (attempt - 1), fileSizeOrZero(task.partPath)))
         {
            return FileOutcome::Cancelled;
         }

         // Continue a partial download if there is one that makes sense.
         std::uint64_t have = fileSizeOrZero(task.partPath);
         if (task.size != 0 && have > task.size)
         {
            fs::remove(task.partPath, error);
            have = 0;
         }

         if (task.size == 0 || have != task.size)
         {
            const HttpResult result = mHttp.download(
               {task.url, task.partPath, have},
               [&](std::uint64_t received, std::uint64_t total)
               {
                  if (task.size == 0 && total != 0)
                  {
                     mBytesTotal = std::max(mBytesTotal, mBytesDone + total);
                  }
                  return report(received);
               });
            if (result.cancelled)
            {
               return FileOutcome::Cancelled;
            }
            if (result.status == 416)
            {
               fs::remove(task.partPath, error); // our partial file doesn't fit the file on the server
               lastError = "The partial download didn't match the server's file";
               continue;
            }
            if (!result.ok())
            {
               lastError = result.error + " (" + task.name + ")";
               if (!result.retryable)
               {
                  message = lastError;
                  return FileOutcome::Failed;
               }
               continue;
            }
         }

         // Size, then checksum, must match before the file is moved into place.
         const std::uint64_t size = fileSizeOrZero(task.partPath);
         if (task.size != 0 && size != task.size)
         {
            lastError = "Wrong file size for " + task.name + ": expected " + std::to_string(task.size) + ", got " +
                        std::to_string(size);
            if (size > task.size)
            {
               fs::remove(task.partPath, error);
            }
            continue;
         }
         if (!task.sha256.empty())
         {
            bool cancelled = false;
            const std::string hash = sha256File(task.partPath,
                                                [&](std::uint64_t hashed)
                                                {
                                                   cancelled = !report(size == 0 ? 0 : size);
                                                   (void)hashed;
                                                   return !cancelled;
                                                });
            if (cancelled)
            {
               return FileOutcome::Cancelled;
            }
            if (hash != task.sha256)
            {
               lastError = "Checksum mismatch for " + task.name;
               fs::remove(task.partPath, error);
               continue;
            }
         }

         fs::create_directories(task.finalPath.parent_path(), error);
         fs::rename(task.partPath, task.finalPath, error);
         if (error)
         {
            message = "Could not move " + task.name + " into place: " + error.message();
            return FileOutcome::Failed;
         }
         return FileOutcome::Done;
      }

      message = lastError;
      return FileOutcome::Failed;
   }

   HttpClient &mHttp;
   InstallOptions mOptions;
   const InstallProgressFn &mProgress;
   std::vector<Task> mTasks;
   std::size_t mIndex = 0;
   std::uint64_t mBytesDone = 0;
   std::uint64_t mBytesTotal = 0;
};
} // namespace

ModelDownloader::ModelDownloader(HttpClient &http, InstallOptions options) : mHttp(http), mOptions(options) {}

InstallResult ModelDownloader::install(const ModelDefinition &model, std::string_view root,
                                       const InstallProgressFn &progress)
{
   return install(modelParts(model), root, progress);
}

InstallResult ModelDownloader::install(const std::vector<const manifest::ModelInfo *> &parts, std::string_view root,
                                       const InstallProgressFn &progress)
{
   try
   {
      Installation installation(mHttp, mOptions, progress);
      return installation.run(parts, root);
   }
   catch (const std::exception &exception)
   {
      return {InstallStatus::Failed, exception.what()};
   }
}
} // namespace openvino_audacity
