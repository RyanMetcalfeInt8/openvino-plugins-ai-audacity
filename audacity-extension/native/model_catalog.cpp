// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "model_catalog.h"

#include <algorithm>
#include <cstddef>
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

void collectMissing(const manifest::ModelInfo &info, std::string_view root, std::vector<std::string> &missing)
{
   const auto base = pathFor(root, info.relative_path);
   for (std::size_t index = 0; index < info.file_count; ++index)
   {
      const manifest::ModelFileInfo &file = info.files[index];
      const auto path = base / std::filesystem::u8path(file.name);
      std::error_code error;
      bool present = std::filesystem::is_regular_file(path, error) && !error;
      if (present && file.expected_size != 0)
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

std::vector<std::string> missingFiles(const ModelDefinition &definition, std::string_view root)
{
   std::vector<std::string> missing;
   if (root.empty() || !definition.info)
   {
      return missing;
   }
   for (std::size_t index = 0; index < definition.info->dependency_count; ++index)
   {
      if (const auto *dependency = findById(definition.info->dependencies[index]))
      {
         collectMissing(*dependency, root, missing);
      }
      else
      {
         missing.push_back(std::string("<unknown dependency ") + definition.info->dependencies[index] + ">");
      }
   }
   collectMissing(*definition.info, root, missing);
   return missing;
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
      if (missingFiles(*definition, root).empty())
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
