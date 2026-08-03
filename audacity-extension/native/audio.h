// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "extension_api.h"
#include "native_object.h"

namespace openvino_audacity
{
struct AudioData
{
   explicit AudioData(uint32_t channels, double rate);

   uint32_t channelCount = 0;
   double sampleRate = 0.0;
   std::vector<std::shared_ptr<std::vector<float>>> samples;
};

class NativeAudio final : public NativeObject
{
 public:
   explicit NativeAudio(std::shared_ptr<AudioData> data);

   const std::shared_ptr<AudioData> &data() const;

 private:
   std::shared_ptr<AudioData> mData;
};

int32_t dispatchAudio(std::string_view call, const ext_value *args, uint32_t count, ext_value &result);
} // namespace openvino_audacity
