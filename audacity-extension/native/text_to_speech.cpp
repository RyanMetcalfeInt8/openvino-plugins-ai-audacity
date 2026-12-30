// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "text_to_speech.h"
#include "model_manager/path_utils.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


#include "audio.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"
#include "text_to_speech/tts.h"

namespace openvino_audacity
{
namespace
{
struct TextBlock
{
   size_t group = 0;
   double start = 0.0;
   std::string text;
};

std::vector<std::string> voices(const InstalledModel &model)
{
   return ov_tts::ScanVoices(model.path);
}

std::string voiceName(std::string_view voice)
{
   return ov_tts::VoiceDisplayLabel(std::string(voice));
}

class TextToSpeechJob final : public Job
{
 public:
   TextToSpeechJob(InstalledModel model, std::string device, std::string cache, std::string voice, std::string language,
                   uint32_t channelCount, std::vector<TextBlock> blocks)
       : mModel(std::move(model)), mDevice(std::move(device)), mCache(std::move(cache)), mVoice(std::move(voice)),
         mLanguage(std::move(language)), mChannelCount(channelCount), mBlocks(std::move(blocks))
   {
      if (!mModel.definition || mDevice.empty() || mVoice.empty() || mLanguage.empty() || mChannelCount == 0 ||
          mChannelCount > 2 || mBlocks.empty() ||
          std::any_of(mBlocks.begin(), mBlocks.end(), [](const TextBlock &block)
                      { return !std::isfinite(block.start) || block.start < 0.0 || block.text.empty(); }))
      {
         throw std::invalid_argument("Invalid text-to-speech job");
      }
   }

   void run() override
   {
      ov_tts::Synthesizer synthesizer(mModel.path, mDevice, mCache, mVoice);

      // The blocks of a group make one output, in the order of the groups' first blocks.
      std::vector<size_t> groups;
      for (const auto &block : mBlocks)
      {
         if (std::find(groups.begin(), groups.end(), block.group) == groups.end())
         {
            groups.push_back(block.group);
         }
      }

      uint32_t sampleRate = 0;
      size_t done = 0;
      std::vector<std::shared_ptr<AudioData>> outputs;
      for (const size_t group : groups)
      {
         std::shared_ptr<AudioData> output;
         for (const auto &block : mBlocks)
         {
            if (block.group != group)
            {
               continue;
            }
            if (cancelled())
            {
               return;
            }
            const auto speech = synthesizer.Generate(block.text, mLanguage);
            if (sampleRate == 0)
            {
               sampleRate = speech.sample_rate;
            }
            else if (sampleRate != speech.sample_rate)
            {
               throw std::runtime_error("Text-to-speech sample rate changed during generation");
            }
            if (!output)
            {
               output = std::make_shared<AudioData>(mChannelCount, sampleRate);
            }

            auto &samples = *output->samples[0];
            const size_t requestedStart = static_cast<size_t>(std::llround(block.start * output->sampleRate));
            samples.resize(std::max(samples.size(), requestedStart), 0.0F);
            samples.insert(samples.end(), speech.samples.begin(), speech.samples.end());
            setProgress(static_cast<double>(++done) / mBlocks.size());
         }
         if (!output || output->samples[0]->empty())
         {
            throw std::runtime_error("Text-to-speech generation returned no audio");
         }
         for (uint32_t channel = 1; channel < output->channelCount; ++channel)
         {
            output->samples[channel] = output->samples[0];
         }
         outputs.push_back(std::move(output));
      }
      for (auto &output : outputs)
      {
         addOutput("Text-to-Speech", std::move(output));
      }
   }

 private:
   InstalledModel mModel;
   std::string mDevice;
   std::string mCache;
   std::string mVoice;
   std::string mLanguage;
   uint32_t mChannelCount = 1;
   std::vector<TextBlock> mBlocks;
};
} // namespace

int32_t dispatchTextToSpeech(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (call == "tts.voiceCount" || call == "tts.voiceToken" || call == "tts.voiceName")
   {
      if (count < 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto available =
         voices(installedModel("text-to-speech", stringArgument(args, count, 0), stringArgument(args, count, 1)));
      if (call == "tts.voiceCount")
      {
         if (count != 2)
         {
            return EXT_STATUS_INVALID_ARGUMENT;
         }
         returnNumber(result, static_cast<double>(available.size()));
         return EXT_STATUS_OK;
      }
      if (count != 3)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto index = static_cast<size_t>(numberArgument(args, count, 2));
      if (index >= available.size())
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnString(result, call == "tts.voiceToken" ? available[index] : voiceName(available[index]));
      return EXT_STATUS_OK;
   }
   return EXT_STATUS_UNKNOWN_CALL;
}

std::vector<std::string> textToSpeechVoices(const std::string &root, const std::string &model)
{
   return voices(installedModel("text-to-speech", root, model));
}

Job *createTextToSpeechJob(const std::string &root, const std::string &model, const std::string &device,
                           const std::string &cacheFolder, bool cacheEnabled, const std::string &voice,
                           const std::string &language, uint32_t channelCount,
                           const std::vector<std::tuple<size_t, double, std::string>> &blocks)
{
   std::vector<TextBlock> textBlocks;
   for (const auto &block : blocks)
   {
      textBlocks.push_back({std::get<0>(block), std::get<1>(block), std::get<2>(block)});
   }
   return new TextToSpeechJob(installedModel("text-to-speech", root, model), device,
                              cacheEnabled ? cacheFolder : std::string{}, voice, language, channelCount,
                              std::move(textBlocks));
}
} // namespace openvino_audacity
