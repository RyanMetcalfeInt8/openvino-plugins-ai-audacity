// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "model_download_manifest_info.h"

namespace openvino_audacity
{
// A model known to the extension. All of the data comes from the generated download manifest
// (model_downloads/manifests/*.json -> mod-openvino/model_download_manifest_info.h), which is shared
// with the AU3 plugins. Nothing here is maintained by hand.
struct ModelDefinition
{
   std::string_view effect;       // extension effect key, e.g. "noise-suppression"
   std::string_view token;        // the manifest model id, e.g. "noise_suppression_deepfilternet3"
   std::string_view name;         // display name
   std::string_view relativePath; // folder under the model root that is handed to the inference engine
   const model_download_manifest::ModelInfo *info = nullptr;
};

struct InstalledModel
{
   const ModelDefinition *definition = nullptr;
   std::filesystem::path path;
};

// Every user-selectable model of every effect.
std::vector<const ModelDefinition *> allKnownModels();

// The model with the given manifest id, or nullptr.
const ModelDefinition *findModel(std::string_view token);

// Every user-selectable model of an effect, installed or not. (Dependency-only entries, such as the
// files shared by all Super Resolution models, are not listed.)
std::vector<const ModelDefinition *> knownModels(std::string_view effect);

// The manifest entries that make up a model, in install order: its dependencies first, then the model itself.
// Each entry has its own folder (relative_path), URL, and file list.
std::vector<const model_download_manifest::ModelInfo *> modelParts(const ModelDefinition &definition);

// The files of a model (including those of its dependencies) that are missing or have the wrong size
// under the given model root. Empty means the model is completely installed.
std::vector<std::string> missingFiles(const ModelDefinition &definition, std::string_view root);

// The models of an effect that are completely installed under the model root.
std::vector<InstalledModel> installedModels(std::string_view effect, std::string_view root);

InstalledModel installedModel(std::string_view effect, std::string_view root, std::string_view token);
} // namespace openvino_audacity
