// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "dispatch.h"

namespace openvino_audacity
{
namespace
{
constexpr uint32_t MAX_CHANNELS = 2;

NativeAudio &audioArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   return nativeObject<NativeAudio>(argument(args, count, index, EXT_VALUE_OBJECT).as_object,
                                    NativeObject::Kind::Audio);
}

size_t sampleCount(const AudioData &audio)
{
   return audio.samples.empty() ? 0 : audio.samples.front()->size();
}
} // namespace

AudioData::AudioData(uint32_t channels, double rate) : channelCount(channels), sampleRate(rate), samples(channels)
{
   if (channels == 0 || channels > MAX_CHANNELS || !std::isfinite(rate) || rate <= 0.0)
   {
      throw std::invalid_argument("Invalid audio format");
   }
   for (auto &channel : samples)
   {
      channel = std::make_shared<std::vector<float>>();
   }
}

NativeAudio::NativeAudio(std::shared_ptr<AudioData> data) : NativeObject(Kind::Audio), mData(std::move(data))
{
   if (!mData)
   {
      throw std::invalid_argument("Invalid audio data");
   }
}

const std::shared_ptr<AudioData> &NativeAudio::data() const
{
   return mData;
}

int32_t dispatchAudio(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (call == "audio.create")
   {
      if (count != 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto channels = static_cast<uint32_t>(numberArgument(args, count, 0));
      const double rate = numberArgument(args, count, 1);
      returnObject(result, new NativeAudio(std::make_shared<AudioData>(channels, rate)));
      return EXT_STATUS_OK;
   }
   if (call == "audio.append")
   {
      if (count < 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      auto &audio = *audioArgument(args, count, 0).data();
      if (count != audio.channelCount + 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }

      size_t appended = std::numeric_limits<size_t>::max();
      std::vector<ext_buffer> buffers;
      buffers.reserve(audio.channelCount);
      for (uint32_t channel = 0; channel < audio.channelCount; ++channel)
      {
         const ext_buffer buffer = bufferArgument(args, count, channel + 1);
         if (buffer.size % sizeof(float) != 0)
         {
            return EXT_STATUS_INVALID_ARGUMENT;
         }
         const size_t samples = static_cast<size_t>(buffer.size / sizeof(float));
         if (appended != std::numeric_limits<size_t>::max() && samples != appended)
         {
            return EXT_STATUS_INVALID_ARGUMENT;
         }
         appended = samples;
         buffers.push_back(buffer);
      }

      if (appended != 0)
      {
         for (uint32_t channel = 0; channel < audio.channelCount; ++channel)
         {
            const auto *first = static_cast<const float *>(buffers[channel].data);
            audio.samples[channel]->insert(audio.samples[channel]->end(), first, first + appended);
         }
      }
      returnNone(result);
      return EXT_STATUS_OK;
   }
   if (call == "audio.channelCount" || call == "audio.sampleRate" || call == "audio.sampleCount")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto &audio = *audioArgument(args, count, 0).data();
      if (call == "audio.channelCount")
      {
         returnNumber(result, audio.channelCount);
      }
      else if (call == "audio.sampleRate")
      {
         returnNumber(result, audio.sampleRate);
      }
      else
      {
         returnNumber(result, static_cast<double>(sampleCount(audio)));
      }
      return EXT_STATUS_OK;
   }
   if (call == "audio.read")
   {
      if (count < 3)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto &audio = *audioArgument(args, count, 0).data();
      if (count != audio.channelCount + 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const double declaredOffset = numberArgument(args, count, 1);
      if (declaredOffset < 0.0 || std::trunc(declaredOffset) != declaredOffset)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto offset = static_cast<size_t>(declaredOffset);
      const size_t total = sampleCount(audio);
      if (offset > total)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }

      size_t requested = std::numeric_limits<size_t>::max();
      std::vector<ext_buffer> buffers;
      buffers.reserve(audio.channelCount);
      for (uint32_t channel = 0; channel < audio.channelCount; ++channel)
      {
         const ext_buffer buffer = bufferArgument(args, count, channel + 2);
         if (buffer.size % sizeof(float) != 0)
         {
            return EXT_STATUS_INVALID_ARGUMENT;
         }
         const size_t capacity = static_cast<size_t>(buffer.size / sizeof(float));
         if (requested != std::numeric_limits<size_t>::max() && capacity != requested)
         {
            return EXT_STATUS_INVALID_ARGUMENT;
         }
         requested = capacity;
         buffers.push_back(buffer);
      }

      const size_t copied = std::min(requested, total - offset);
      if (copied != 0)
      {
         for (uint32_t channel = 0; channel < audio.channelCount; ++channel)
         {
            std::memcpy(buffers[channel].data, audio.samples[channel]->data() + offset, copied * sizeof(float));
         }
      }
      returnNumber(result, static_cast<double>(copied));
      return EXT_STATUS_OK;
   }
   return EXT_STATUS_UNKNOWN_CALL;
}
} // namespace openvino_audacity
