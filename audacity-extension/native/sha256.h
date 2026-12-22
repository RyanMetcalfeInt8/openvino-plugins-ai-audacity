// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>

namespace openvino_audacity
{
// Portable SHA-256 (FIPS 180-4). The same code runs on every platform, so no OS crypto API is needed.
class Sha256
{
 public:
   Sha256();

   void update(const void *data, std::size_t size);

   // Finishes the hash and returns it as 64 lowercase hex characters. The object can't be reused afterwards.
   std::string finish();

 private:
   void compress(const std::uint8_t *block);

   std::array<std::uint32_t, 8> mState;
   std::array<std::uint8_t, 64> mBuffer;
   std::size_t mBuffered = 0;
   std::uint64_t mTotalBytes = 0;
};

std::string sha256Hex(const void *data, std::size_t size);

// Hashes a file. progress(bytesHashed) is called after each chunk; returning false stops and makes the function
// return an empty string. An unreadable file also gives an empty string.
std::string sha256File(const std::filesystem::path &path, const std::function<bool(std::uint64_t)> &progress = {});
} // namespace openvino_audacity
