// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// What is on disk for the models of the download manifest (model_downloads/manifests -> model_download_manifest_info.h):
// which files a model needs, whether they are all there, and the revision stamps. Shared by every host (Audacity 3,
// Audacity 4); no Audacity or wx types. Installing (downloading) is model_downloader.h.

#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "model_download_manifest_info.h"

namespace ov_models
{
// The manifest entry with the given model id, or nullptr.
const model_download_manifest::ModelInfo *findModelInfo(std::string_view id);

// The manifest entries that make up a model, in install order: its dependencies first, then the model itself. Each entry
// has its own folder (relative_path), URL, and file list. A dependency that the manifest doesn't know is left out (see
// missingFiles).
std::vector<const model_download_manifest::ModelInfo *> modelParts(const model_download_manifest::ModelInfo &model);

// <root>/<relative>, both UTF-8.
std::filesystem::path pathFor(std::string_view root, std::string_view relative);

// The folder of a model (its relative_path) under the model root.
std::filesystem::path modelFolder(const model_download_manifest::ModelInfo &model, std::string_view root);

// The files of one part that are missing or have the wrong size under the given model root.
std::vector<std::string> missingPartFiles(const model_download_manifest::ModelInfo &part, std::string_view root);

// The files of a model (including those of its dependencies) that are missing or have the wrong size. Empty means the
// model is completely installed (see isOutdated for the revision).
std::vector<std::string> missingFiles(const model_download_manifest::ModelInfo &model, std::string_view root);

// Revision stamps. Every installed part of a model has a file ".ov_model_revision" ("revision=<value>") in its folder,
// written after its files were verified. It holds the manifest's revision (normally the Hugging Face commit the files
// come from). Files that are all present but carry no stamp, or another revision than this build expects, are
// "outdated": they are not offered to the effects until they are installed again, which only downloads files whose
// checksum differs.
std::string_view revisionStampName();
std::string installedRevision(const model_download_manifest::ModelInfo &part, std::string_view root); // "" if none
bool revisionCurrent(const model_download_manifest::ModelInfo &part, std::string_view root);
// Returns an error message, empty on success. Does nothing for a part without a revision.
std::string writeRevisionStamp(const model_download_manifest::ModelInfo &part, std::string_view root);

// All files present, but a stamp is missing or differs.
bool isOutdated(const model_download_manifest::ModelInfo &model, std::string_view root);

// Development aid: environment variable OPENVINO_AI_SKIP_MODEL_CHECKS (any value but "" or "0"; the older name
// OPENVINO_AI_SKIP_MODEL_SIZE_CHECK works too) makes the file sizes and revision stamps be ignored, so that a
// re-exported model, or one copied by hand, can be tried out.
bool modelChecksDisabled();

// Completely installed and up to date.
bool isInstalled(const model_download_manifest::ModelInfo &model, std::string_view root);
} // namespace ov_models
