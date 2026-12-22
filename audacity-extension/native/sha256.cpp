// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "sha256.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

namespace openvino_audacity
{
namespace
{
constexpr std::uint32_t K[64] = {
   0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
   0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
   0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
   0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
   0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
   0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
   0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

constexpr std::uint32_t rotr(std::uint32_t value, unsigned count)
{
   return (value >> count) | (value << (32 - count));
}
} // namespace

Sha256::Sha256()
   : mState{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19}, mBuffer{}
{
}

void Sha256::compress(const std::uint8_t *block)
{
   std::uint32_t w[64];
   for (int i = 0; i < 16; ++i)
   {
      w[i] = (std::uint32_t(block[i * 4]) << 24) | (std::uint32_t(block[i * 4 + 1]) << 16) |
             (std::uint32_t(block[i * 4 + 2]) << 8) | std::uint32_t(block[i * 4 + 3]);
   }
   for (int i = 16; i < 64; ++i)
   {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
   }

   std::uint32_t a = mState[0], b = mState[1], c = mState[2], d = mState[3];
   std::uint32_t e = mState[4], f = mState[5], g = mState[6], h = mState[7];
   for (int i = 0; i < 64; ++i)
   {
      const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t choose = (e & f) ^ (~e & g);
      const std::uint32_t temp1 = h + s1 + choose + K[i] + w[i];
      const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = s0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
   }
   mState[0] += a;
   mState[1] += b;
   mState[2] += c;
   mState[3] += d;
   mState[4] += e;
   mState[5] += f;
   mState[6] += g;
   mState[7] += h;
}

void Sha256::update(const void *data, std::size_t size)
{
   const auto *bytes = static_cast<const std::uint8_t *>(data);
   mTotalBytes += size;
   if (mBuffered > 0)
   {
      const std::size_t take = std::min(size, mBuffer.size() - mBuffered);
      std::memcpy(mBuffer.data() + mBuffered, bytes, take);
      mBuffered += take;
      bytes += take;
      size -= take;
      if (mBuffered == mBuffer.size())
      {
         compress(mBuffer.data());
         mBuffered = 0;
      }
   }
   while (size >= 64)
   {
      compress(bytes);
      bytes += 64;
      size -= 64;
   }
   if (size > 0)
   {
      std::memcpy(mBuffer.data(), bytes, size);
      mBuffered = size;
   }
}

std::string Sha256::finish()
{
   const std::uint64_t bitLength = mTotalBytes * 8;
   const std::uint8_t one = 0x80;
   update(&one, 1);
   const std::uint8_t zero = 0;
   while (mBuffered != 56)
   {
      update(&zero, 1);
   }
   std::uint8_t length[8];
   for (int i = 0; i < 8; ++i)
   {
      length[i] = static_cast<std::uint8_t>(bitLength >> (56 - 8 * i));
   }
   update(length, 8);

   static const char digits[] = "0123456789abcdef";
   std::string hex;
   hex.reserve(64);
   for (std::uint32_t word : mState)
   {
      for (int shift = 28; shift >= 0; shift -= 4)
      {
         hex.push_back(digits[(word >> shift) & 0xf]);
      }
   }
   return hex;
}

std::string sha256Hex(const void *data, std::size_t size)
{
   Sha256 hash;
   hash.update(data, size);
   return hash.finish();
}

std::string sha256File(const std::filesystem::path &path, const std::function<bool(std::uint64_t)> &progress)
{
   std::ifstream file(path, std::ios::binary);
   if (!file)
   {
      return {};
   }
   Sha256 hash;
   std::vector<char> buffer(1 << 20);
   std::uint64_t done = 0;
   while (file)
   {
      file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
      const auto count = static_cast<std::size_t>(file.gcount());
      if (count == 0)
      {
         break;
      }
      hash.update(buffer.data(), count);
      done += count;
      if (progress && !progress(done))
      {
         return {};
      }
   }
   if (file.bad())
   {
      return {};
   }
   return hash.finish();
}
} // namespace openvino_audacity
