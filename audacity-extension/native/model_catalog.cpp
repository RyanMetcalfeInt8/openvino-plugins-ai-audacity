// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "model_catalog.h"
#include "model_manager/path_utils.h"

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
   if (!definition.info)
   {
      return {};
   }
   return ov_models::modelParts(*definition.info);
}

std::vector<std::string> missingFiles(const ModelDefinition &definition, std::string_view root)
{
   if (root.empty() || !definition.info)
   {
      return {};
   }
   return ov_models::missingFiles(*definition.info, root);
}

bool isOutdated(const ModelDefinition &definition, std::string_view root)
{
   return definition.info && ov_models::isOutdated(*definition.info, root);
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
         result.push_back({definition, ov_models::pathFor(root, definition->relativePath)});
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
