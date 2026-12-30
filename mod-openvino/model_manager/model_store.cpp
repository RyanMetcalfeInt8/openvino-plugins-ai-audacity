// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "model_store.h"
#include "path_utils.h"

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <system_error>

namespace ov_models
{
namespace manifest = model_download_manifest;

namespace
{
bool environmentFlag(const char *name)
{
   const char *value = std::getenv(name);
   return value && *value && std::string_view(value) != "0";
}

std::filesystem::path stampPath(const manifest::ModelInfo &part, std::string_view root)
{
   return pathFor(root, part.relative_path) / std::filesystem::u8path(std::string(revisionStampName()));
}
} // namespace

const manifest::ModelInfo *findModelInfo(std::string_view id)
{
   for (std::size_t index = 0; index < manifest::kModelCount; ++index)
   {
      if (id == manifest::kModels[index].model_id)
      {
         return &manifest::kModels[index];
      }
   }
   return nullptr;
}

std::vector<const manifest::ModelInfo *> modelParts(const manifest::ModelInfo &model)
{
   std::vector<const manifest::ModelInfo *> parts;
   for (std::size_t index = 0; index < model.dependency_count; ++index)
   {
      if (const auto *dependency = findModelInfo(model.dependencies[index]))
      {
         parts.push_back(dependency);
      }
   }
   parts.push_back(&model);
   return parts;
}

std::filesystem::path pathFor(std::string_view root, std::string_view relative)
{
   return std::filesystem::u8path(std::string(root)) / std::filesystem::u8path(std::string(relative));
}

std::filesystem::path modelFolder(const manifest::ModelInfo &model, std::string_view root)
{
   return pathFor(root, model.relative_path);
}

std::vector<std::string> missingPartFiles(const manifest::ModelInfo &part, std::string_view root)
{
   std::vector<std::string> missing;
   const bool skipSize = modelChecksDisabled();
   const auto base = pathFor(root, part.relative_path);
   for (std::size_t index = 0; index < part.file_count; ++index)
   {
      const manifest::ModelFileInfo &file = part.files[index];
      const auto path = base / std::filesystem::u8path(file.name);
      std::error_code error;
      bool present = std::filesystem::is_regular_file(path, error) && !error;
      if (present && file.expected_size != 0 && !skipSize)
      {
         present = std::filesystem::file_size(path, error) == file.expected_size && !error;
      }
      if (!present)
      {
         missing.push_back(std::string(part.relative_path) + "/" + file.name);
      }
   }
   return missing;
}

std::vector<std::string> missingFiles(const manifest::ModelInfo &model, std::string_view root)
{
   std::vector<std::string> missing;
   if (root.empty())
   {
      return missing;
   }
   for (std::size_t index = 0; index < model.dependency_count; ++index)
   {
      if (!findModelInfo(model.dependencies[index]))
      {
         missing.push_back(std::string("<unknown dependency ") + model.dependencies[index] + ">");
      }
   }
   for (const auto *part : modelParts(model))
   {
      const auto partMissing = missingPartFiles(*part, root);
      missing.insert(missing.end(), partMissing.begin(), partMissing.end());
   }
   return missing;
}

std::string_view revisionStampName()
{
   return ".ov_model_revision";
}

bool modelChecksDisabled()
{
   return environmentFlag("OPENVINO_AI_SKIP_MODEL_CHECKS") || environmentFlag("OPENVINO_AI_SKIP_MODEL_SIZE_CHECK");
}

std::string installedRevision(const manifest::ModelInfo &part, std::string_view root)
{
   std::ifstream file(stampPath(part, root));
   std::string line;
   while (std::getline(file, line))
   {
      while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
      {
         line.pop_back();
      }
      if (line.rfind("revision=", 0) == 0)
      {
         return line.substr(9);
      }
   }
   return {};
}

bool revisionCurrent(const manifest::ModelInfo &part, std::string_view root)
{
   const std::string_view expected = part.revision ? part.revision : "";
   return expected.empty() || modelChecksDisabled() || installedRevision(part, root) == expected;
}

std::string writeRevisionStamp(const manifest::ModelInfo &part, std::string_view root)
{
   const std::string_view revision = part.revision ? part.revision : "";
   if (revision.empty())
   {
      return {};
   }
   const auto path = stampPath(part, root);
   auto temporary = path;
   temporary += ".tmp";
   std::error_code error;
   std::filesystem::create_directories(path.parent_path(), error);
   {
      std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
      file << "revision=" << revision << "\n";
      if (!file.flush())
      {
         return "Could not write the revision stamp in " + toUtf8(path.parent_path());
      }
   }
   std::filesystem::remove(path, error);
   std::filesystem::rename(temporary, path, error);
   if (error)
   {
      return "Could not write the revision stamp in " + toUtf8(path.parent_path()) + ": " + error.message();
   }
   return {};
}

bool isOutdated(const manifest::ModelInfo &model, std::string_view root)
{
   if (root.empty() || !missingFiles(model, root).empty())
   {
      return false;
   }
   for (const auto *part : modelParts(model))
   {
      if (!revisionCurrent(*part, root))
      {
         return true;
      }
   }
   return false;
}

bool isInstalled(const manifest::ModelInfo &model, std::string_view root)
{
   return !root.empty() && missingFiles(model, root).empty() && !isOutdated(model, root);
}
} // namespace ov_models
