// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "model_manager.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <system_error>

#include "dispatch.h"
#include "model_manager/http_client.h"
#include "job.h"
#include "model_cards.h"
#include "model_manager/model_downloader.h"

namespace openvino_audacity
{
using namespace ov_models;

namespace
{
namespace manifest = model_download_manifest;
namespace fs = std::filesystem;

std::string jsonString(std::string_view text)
{
   std::string result = "\"";
   for (const char raw : text)
   {
      const auto c = static_cast<unsigned char>(raw);
      switch (c)
      {
      case '"': result += "\\\""; break;
      case '\\': result += "\\\\"; break;
      case '\n': result += "\\n"; break;
      case '\r': result += "\\r"; break;
      case '\t': result += "\\t"; break;
      default:
         if (c < 0x20)
         {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
            result += buffer;
         }
         else
         {
            result.push_back(raw);
         }
      }
   }
   result.push_back('"');
   return result;
}

fs::path rootPath(std::string_view root)
{
   return fs::u8path(std::string(root));
}

fs::path stagedPath(const fs::path &root, const manifest::ModelInfo &part, const manifest::ModelFileInfo &file)
{
   return root / ".downloads" / fs::u8path(part.relative_path) / fs::u8path(std::string(file.name) + ".part");
}

bool isDownloadable(const ModelDefinition &model)
{
   for (const auto *part : modelParts(model))
   {
      if (std::string_view(part->base_url).empty())
      {
         return false;
      }
      for (std::size_t index = 0; index < part->file_count; ++index)
      {
         if (std::string_view(part->files[index].expected_sha256).empty())
         {
            return false;
         }
      }
   }
   return true;
}

void removeEmptyFolders(fs::path folder, const fs::path &root)
{
   std::error_code error;
   while (!folder.empty() && folder != root && folder.string().size() > root.string().size())
   {
      if (!fs::remove(folder, error)) // fails if not empty
      {
         break;
      }
      folder = folder.parent_path();
   }
}

class InstallJob final : public Job
{
 public:
   InstallJob(std::string root, const ModelDefinition &model) : mRoot(std::move(root)), mModel(model) {}

   void run() override
   {
      setState("running", {});
      auto client = makeHttpClient();
      if (!client)
      {
         setState("failed", "This platform has no HTTP download backend yet");
         throw std::runtime_error("This platform has no HTTP download backend yet");
      }

      ModelDownloader downloader(*client);
      const InstallResult result = downloader.install(
         *mModel.info, mRoot,
         [this](const InstallProgress &progress)
         {
            {
               std::lock_guard<std::mutex> guard(mMutex);
               mBytesDone = progress.bytesDone;
               mBytesTotal = progress.bytesTotal;
               mFile = progress.currentFile;
               mFileIndex = progress.fileIndex;
               mFileCount = progress.fileCount;
            }
            setProgress(progress.bytesTotal ? static_cast<double>(progress.bytesDone) / static_cast<double>(progress.bytesTotal)
                                            : 0.0);
            return !cancelled();
         });

      switch (result.status)
      {
      case InstallStatus::Installed:
         setProgress(1.0);
         setState("installed", {});
         return;
      case InstallStatus::Cancelled:
         setState("cancelled", {});
         return;
      case InstallStatus::Failed:
         setState("failed", result.error);
         throw std::runtime_error(result.error);
      }
   }

   std::string stateJson() const
   {
      std::lock_guard<std::mutex> guard(mMutex);
      return "{\"status\":" + jsonString(mStatus) + ",\"error\":" + jsonString(mError) +
             ",\"bytesDone\":" + std::to_string(mBytesDone) + ",\"bytesTotal\":" + std::to_string(mBytesTotal) +
             ",\"file\":" + jsonString(mFile) + ",\"fileIndex\":" + std::to_string(mFileIndex) +
             ",\"fileCount\":" + std::to_string(mFileCount) + "}";
   }

 private:
   void setState(std::string status, std::string error)
   {
      std::lock_guard<std::mutex> guard(mMutex);
      mStatus = std::move(status);
      mError = std::move(error);
   }

   const std::string mRoot;
   const ModelDefinition &mModel;
   mutable std::mutex mMutex;
   std::string mStatus = "idle";
   std::string mError;
   std::string mFile;
   std::uint64_t mBytesDone = 0;
   std::uint64_t mBytesTotal = 0;
   std::size_t mFileIndex = 0;
   std::size_t mFileCount = 0;
};

const ModelDefinition &modelArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   const auto *model = findModel(stringArgument(args, count, index));
   if (!model)
   {
      throw std::invalid_argument("Unknown model");
   }
   return *model;
}
} // namespace

std::string catalogJson(std::string_view root)
{
   const fs::path base = rootPath(root);
   std::string json = "{\"models\":[";
   bool first = true;
   for (const ModelDefinition *model : allKnownModels())
   {
      std::size_t files = 0;
      std::uint64_t bytes = 0;
      bool anyStaged = false;
      for (const auto *part : modelParts(*model))
      {
         for (std::size_t index = 0; index < part->file_count; ++index)
         {
            ++files;
            bytes += part->files[index].expected_size;
            if (!root.empty())
            {
               std::error_code error;
               anyStaged = anyStaged || fs::exists(stagedPath(base, *part, part->files[index]), error);
            }
         }
      }

      // Which files are missing, and how many bytes are still to fetch.
      std::set<std::string> missing;
      for (const std::string &name : missingFiles(*model, root))
      {
         missing.insert(name);
      }
      std::uint64_t missingBytes = 0;
      for (const auto *part : modelParts(*model))
      {
         for (std::size_t index = 0; index < part->file_count; ++index)
         {
            if (missing.count(std::string(part->relative_path) + "/" + part->files[index].name))
            {
               missingBytes += part->files[index].expected_size;
            }
         }
      }

      // "update": all files are there, but they are not of the revision this build expects (or have no stamp).
      const char *state = missing.empty() ? (isOutdated(*model, root) ? "update" : "installed")
                                          : (missing.size() < files || anyStaged ? "partial" : "missing");
      if (!first)
      {
         json += ",";
      }
      first = false;
      json += "{\"effect\":" + jsonString(model->effect) + ",\"effectName\":" + jsonString(model->info->effect) +
              ",\"id\":" + jsonString(model->token) + ",\"name\":" + jsonString(model->name) +
              ",\"state\":" + jsonString(state) + ",\"files\":" + std::to_string(files) +
              ",\"missingFiles\":" + std::to_string(missing.size()) + ",\"bytes\":" + std::to_string(bytes) +
              ",\"missingBytes\":" + std::to_string(missingBytes) +
              ",\"downloadable\":" + (isDownloadable(*model) ? "true" : "false") + "}";
   }
   json += "]}";
   return json;
}

std::size_t removeModel(const ModelDefinition &model, std::string_view root)
{
   if (root.empty() || !model.info)
   {
      return 0;
   }
   const fs::path base = rootPath(root);
   const auto parts = modelParts(model);

   // Shared dependency files stay if another installed model still needs them.
   std::set<std::string> keep;
   for (const ModelDefinition *other : allKnownModels())
   {
      if (other == &model || !missingFiles(*other, root).empty())
      {
         continue;
      }
      for (const auto *part : modelParts(*other))
      {
         keep.insert(part->model_id);
      }
   }

   std::size_t removed = 0;
   std::error_code error;
   for (const auto *part : parts)
   {
      if (part != model.info && keep.count(part->model_id))
      {
         continue;
      }
      for (std::size_t index = 0; index < part->file_count; ++index)
      {
         const manifest::ModelFileInfo &file = part->files[index];
         const fs::path path = base / fs::u8path(part->relative_path) / fs::u8path(file.name);
         if (fs::remove(path, error))
         {
            ++removed;
            removeEmptyFolders(path.parent_path(), base);
         }
         const fs::path staged = stagedPath(base, *part, file);
         if (fs::remove(staged, error))
         {
            removeEmptyFolders(staged.parent_path(), base);
         }
      }
      const fs::path stamp = base / fs::u8path(part->relative_path) / fs::u8path(std::string(revisionStampName()));
      if (fs::remove(stamp, error))
      {
         removeEmptyFolders(stamp.parent_path(), base);
      }
   }
   return removed;
}

int32_t dispatchModelManager(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (call == "catalog.list")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnString(result, catalogJson(stringArgument(args, count, 0)));
      return EXT_STATUS_OK;
   }
   if (call == "catalog.installJob")
   {
      if (count != 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnObject(result, new InstallJob(std::string(stringArgument(args, count, 0)), modelArgument(args, count, 1)));
      return EXT_STATUS_OK;
   }
   if (call == "catalog.installState")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      auto &job = nativeObject<Job>(argument(args, count, 0, EXT_VALUE_OBJECT).as_object, NativeObject::Kind::Job);
      const auto *install = dynamic_cast<const InstallJob *>(&job);
      if (!install)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnString(result, install->stateJson());
      return EXT_STATUS_OK;
   }
   if (call == "catalog.card")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto *model = findModel(stringArgument(args, count, 0));
      returnString(result, model && model->info ? std::string(modelCardHtml(model->info->info_key)) : std::string{});
      return EXT_STATUS_OK;
   }
   if (call == "catalog.remove")
   {
      if (count != 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnNumber(result, static_cast<double>(removeModel(modelArgument(args, count, 1), stringArgument(args, count, 0))));
      return EXT_STATUS_OK;
   }
   return EXT_STATUS_UNKNOWN_CALL;
}
} // namespace openvino_audacity
