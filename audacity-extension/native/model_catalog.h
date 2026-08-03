// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace openvino_audacity
{
struct ModelDefinition
{
   std::string_view effect;
   std::string_view token;
   std::string_view name;
   std::string_view relativePath;
   std::vector<std::string_view> requiredFiles;
};

struct InstalledModel
{
   const ModelDefinition *definition = nullptr;
   std::filesystem::path path;
};

std::vector<InstalledModel> installedModels(std::string_view effect, std::string_view root);

InstalledModel installedModel(std::string_view effect, std::string_view root, std::string_view token);
} // namespace openvino_audacity
