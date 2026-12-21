// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <filesystem>
#include <string>

// path::u8string() returns std::u8string in C++20 but std::string in C++17.
// Always produce a UTF-8 encoded std::string regardless of the language standard.
inline std::string toUtf8(const std::filesystem::path &path)
{
   const auto u8 = path.u8string();
   return std::string(reinterpret_cast<const char *>(u8.data()), u8.size());
}
