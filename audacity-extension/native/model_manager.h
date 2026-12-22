// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "extension_api.h"
#include "model_catalog.h"

namespace openvino_audacity
{
// All models the extension knows, with their state under the model root, as JSON:
//   {"models":[{"effect":"noise-suppression","effectName":"Noise Suppression","id":"...","name":"...",
//               "state":"installed"|"partial"|"missing","files":N,"missingFiles":M,
//               "bytes":total,"missingBytes":x,"downloadable":true|false}, ...]}
// "partial" means some files (or an interrupted download) are present. "downloadable" is false when the manifest has
// no source or no checksums for the model.
std::string catalogJson(std::string_view root);

// Deletes the files of a model, and the files of shared dependencies that no other installed model needs. Only files
// named in the manifest are touched. Returns how many files were removed.
std::size_t removeModel(const ModelDefinition &model, std::string_view root);

// catalog.list, catalog.installJob, catalog.installState, catalog.card (HTML), catalog.remove
int32_t dispatchModelManager(std::string_view call, const ext_value *args, uint32_t count, ext_value &result);
} // namespace openvino_audacity
