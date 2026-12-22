// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "model_catalog.h"
#include "path_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <stdexcept>
#include <system_error>

namespace openvino_audacity
{
namespace
{
namespace manifest = model_download_manifest;

// Manifest effect names -> extension effect keys.
struct EffectName
{
   std::string_view manifestName;
   std::string_view key;
};

constexpr EffectName EFFECT_NAMES[] = {
   {"Noise Suppression", "noise-suppression"},
   {"Music Separation", "music-separation"},
   {"Music Restoration", "music-restoration"},
   {"Reverb Removal", "reverb-removal"},
   {"Super Resolution", "super-resolution"},
   {"Speech-to-Text", "speech-to-text"},
   {"Text-to-Speech", "text-to-speech"},
   {"Voice Activity Detection", "voice-activity-detection"},
};

std::string_view effectKey(std::string_view manifestName)
{
   for (const auto &entry : EFFECT_NAMES)
   {
      if (entry.manifestName == manifestName)
      {
         return entry.key;
      }
   }
   return {};
}

const manifest::ModelInfo *findById(std::string_view id)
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

const std::vector<ModelDefinition> &definitions()
{
   static const std::vector<ModelDefinition> result = []
   {
      std::vector<ModelDefinition> models;
      for (std::size_t index = 0; index < manifest::kModelCount; ++index)
      {
         const manifest::ModelInfo &info = manifest::kModels[index];
         const std::string_view key = effectKey(info.effect);
         if (key.empty())
         {
            continue;
         }

         // A model that other models list as a dependency is only a bundle of shared files.
         bool isDependencyOnly = false;
         for (std::size_t other = 0; other < manifest::kModelCount && !isDependencyOnly; ++other)
         {
            const manifest::ModelInfo &candidate = manifest::kModels[other];
            for (std::size_t dependency = 0; dependency < candidate.dependency_count; ++dependency)
            {
               if (std::string_view(candidate.dependencies[dependency]) == info.model_id)
               {
                  isDependencyOnly = true;
                  break;
               }
            }
         }
         if (!isDependencyOnly)
         {
            models.push_back({key, info.model_id, info.model_name, info.relative_path, &info});
         }
      }
      return models;
   }();
   return result;
}

std::filesystem::path pathFor(std::string_view root, std::string_view relative)
{
   return std::filesystem::u8path(std::string(root)) / std::filesystem::u8path(std::string(relative));
}

bool environmentFlag(const char *name)
{
   const char *value = std::getenv(name);
   return value && *value && std::string_view(value) != "0";
}

void collectMissing(const manifest::ModelInfo &info, std::string_view root, std::vector<std::string> &missing)
{
   const bool skipSize = modelChecksDisabled();
   const auto base = pathFor(root, info.relative_path);
   for (std::size_t index = 0; index < info.file_count; ++index)
   {
      const manifest::ModelFileInfo &file = info.files[index];
      const auto path = base / std::filesystem::u8path(file.name);
      std::error_code error;
      bool present = std::filesystem::is_regular_file(path, error) && !error;
      if (present && file.expected_size != 0 && !skipSize)
      {
         present = std::filesystem::file_size(path, error) == file.expected_size && !error;
      }
      if (!present)
      {
         missing.push_back(std::string(info.relative_path) + "/" + file.name);
      }
   }
}
} // namespace

std::vector<const ModelDefinition *> allKnownModels()
{
   std::vector<const ModelDefinition *> result;
   for (const auto &definition : definitions())
   {
      result.push_back(&definition);
   }
   return result;
}

const ModelDefinition *findModel(std::string_view token)
{
   for (const auto &definition : definitions())
   {
      if (definition.token == token)
      {
         return &definition;
      }
   }
   return nullptr;
}

std::vector<const ModelDefinition *> knownModels(std::string_view effect)
{
   std::vector<const ModelDefinition *> result;
   for (const auto &definition : definitions())
   {
      if (definition.effect == effect)
      {
         result.push_back(&definition);
      }
   }
   return result;
}

std::vector<const manifest::ModelInfo *> modelParts(const ModelDefinition &definition)
{
   std::vector<const manifest::ModelInfo *> parts;
   if (!definition.info)
   {
      return parts;
   }
   for (std::size_t index = 0; index < definition.info->dependency_count; ++index)
   {
      if (const auto *dependency = findById(definition.info->dependencies[index]))
      {
         parts.push_back(dependency);
      }
   }
   parts.push_back(definition.info);
   return parts;
}

std::vector<std::string> missingFiles(const ModelDefinition &definition, std::string_view root)
{
   std::vector<std::string> missing;
   if (root.empty() || !definition.info)
   {
      return missing;
   }
   for (std::size_t index = 0; index < definition.info->dependency_count; ++index)
   {
      if (!findById(definition.info->dependencies[index]))
      {
         missing.push_back(std::string("<unknown dependency ") + definition.info->dependencies[index] + ">");
      }
   }
   for (const auto *part : modelParts(definition))
   {
      collectMissing(*part, root, missing);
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

namespace
{
std::filesystem::path stampPath(const manifest::ModelInfo &part, std::string_view root)
{
   return pathFor(root, part.relative_path) / std::filesystem::u8path(std::string(revisionStampName()));
}
} // namespace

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

bool isOutdated(const ModelDefinition &definition, std::string_view root)
{
   if (root.empty() || !definition.info || !missingFiles(definition, root).empty())
   {
      return false;
   }
   for (const auto *part : modelParts(definition))
   {
      if (!revisionCurrent(*part, root))
      {
         return true;
      }
   }
   return false;
}

std::vector<InstalledModel> installedModels(std::string_view effect, std::string_view root)
{
   std::vector<InstalledModel> result;
   if (root.empty())
   {
      return result;
   }
   for (const ModelDefinition *definition : knownModels(effect))
   {
      if (missingFiles(*definition, root).empty() && !isOutdated(*definition, root))
      {
         result.push_back({definition, pathFor(root, definition->relativePath)});
      }
   }
   return result;
}

InstalledModel installedModel(std::string_view effect, std::string_view root, std::string_view token)
{
   const auto models = installedModels(effect, root);
   const auto found = std::find_if(models.begin(), models.end(),
                                   [&](const InstalledModel &model) { return model.definition->token == token; });
   if (found == models.end())
   {
      throw std::runtime_error("The selected model is not installed");
   }
   return *found;
}
} // namespace openvino_audacity
