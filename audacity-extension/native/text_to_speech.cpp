// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "text_to_speech.h"
#include "path_utils.h"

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

#include <openvino/genai/speech_generation/text2speech_pipeline.hpp>
#include <openvino/openvino.hpp>

#include "audio.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"

namespace openvino_audacity
{
namespace
{
struct TextBlock
{
   double start = 0.0;
   std::string text;
};

std::vector<std::string> voices(const InstalledModel &model)
{
   std::vector<std::string> result;
   const auto folder = model.path / "voices";
   if (!std::filesystem::is_directory(folder))
   {
      return result;
   }
   for (const auto &entry : std::filesystem::directory_iterator(folder))
   {
      if (entry.is_regular_file() && entry.path().extension() == ".bin")
      {
         result.push_back(toUtf8(entry.path().stem()));
      }
   }
   std::sort(result.begin(), result.end());
   return result;
}

std::string voiceName(std::string_view voice)
{
   if (voice.size() < 4 || voice[2] != '_')
   {
      return std::string(voice);
   }
   std::string_view language;
   switch (voice[0])
   {
   case 'a':
      language = "English (US)";
      break;
   case 'b':
      language = "English (UK)";
      break;
   case 'e':
      language = "Spanish";
      break;
   case 'f':
      language = "French";
      break;
   case 'h':
      language = "Hindi";
      break;
   case 'i':
      language = "Italian";
      break;
   case 'j':
      language = "Japanese";
      break;
   case 'p':
      language = "Portuguese (Brazil)";
      break;
   case 'z':
      language = "Chinese";
      break;
   default:
      return std::string(voice);
   }
   std::string_view gender;
   switch (voice[1])
   {
   case 'm':
      gender = "Male";
      break;
   case 'f':
      gender = "Female";
      break;
   default:
      return std::string(voice);
   }
   return std::string(voice) + " [" + std::string(language) + ", " + std::string(gender) + "]";
}

size_t elementCount(const ov::Shape &shape)
{
   return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

ov::Tensor loadSpeakerEmbedding(const std::filesystem::path &path, const ov::Shape &shape)
{
   const size_t bytes = elementCount(shape) * sizeof(float);
   std::ifstream input(path, std::ios::binary);
   if (!input)
   {
      throw std::runtime_error("Could not open the selected voice");
   }
   ov::Tensor result(ov::element::f32, shape);
   input.read(reinterpret_cast<char *>(result.data<float>()), static_cast<std::streamsize>(bytes));
   if (!input || static_cast<size_t>(input.gcount()) != bytes)
   {
      throw std::runtime_error("The selected voice does not match the text-to-speech model");
   }
   return result;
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
      ov::AnyMap compileProperties;
      if (!mCache.empty() && mDevice != "CPU")
      {
         compileProperties[ov::cache_dir.name()] = mCache;
      }
      ov::genai::Text2SpeechPipeline pipeline(mModel.path, mDevice, compileProperties);
      const auto voicePath = mModel.path / "voices" / std::filesystem::u8path(mVoice + ".bin");
      if (!std::filesystem::is_regular_file(voicePath))
      {
         throw std::runtime_error("The selected voice is not installed");
      }
      const ov::Tensor embedding = loadSpeakerEmbedding(voicePath, pipeline.get_speaker_embedding_shape());

      ov::AnyMap properties{{"language", mLanguage}};

      std::shared_ptr<AudioData> output;
      for (size_t index = 0; index < mBlocks.size(); ++index)
      {
         if (cancelled())
         {
            return;
         }
         auto generated = pipeline.generate(mBlocks[index].text, embedding, properties);
         if (generated.speeches.empty() || generated.output_sample_rate == 0)
         {
            throw std::runtime_error("Text-to-speech generation returned no audio");
         }
         const auto &waveform = generated.speeches[0];
         if (waveform.get_element_type() != ov::element::f32)
         {
            throw std::runtime_error("Text-to-speech generation returned unsupported audio");
         }
         if (!output)
         {
            output = std::make_shared<AudioData>(mChannelCount, generated.output_sample_rate);
         }
         else if (output->sampleRate != generated.output_sample_rate)
         {
            throw std::runtime_error("Text-to-speech sample rate changed during generation");
         }

         auto &samples = *output->samples[0];
         const size_t requestedStart = static_cast<size_t>(std::llround(mBlocks[index].start * output->sampleRate));
         samples.resize(std::max(samples.size(), requestedStart), 0.0F);
         const auto *begin = waveform.data<const float>();
         samples.insert(samples.end(), begin, begin + waveform.get_size());
         setProgress(static_cast<double>(index + 1) / mBlocks.size());
      }
      if (!output || output->samples[0]->empty())
      {
         throw std::runtime_error("Text-to-speech generation returned no audio");
      }
      for (uint32_t channel = 1; channel < output->channelCount; ++channel)
      {
         output->samples[channel] = output->samples[0];
      }
      addOutput("Text-to-Speech", std::move(output));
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
   if (call == "tts.create")
   {
      if (count < 10 || (count - 8) % 2 != 0)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const std::string root(stringArgument(args, count, 0));
      const std::string token(stringArgument(args, count, 1));
      const std::string device(stringArgument(args, count, 2));
      const std::string cacheFolder(stringArgument(args, count, 3));
      const bool cacheEnabled = boolArgument(args, count, 4);
      const std::string voice(stringArgument(args, count, 5));
      const std::string language(stringArgument(args, count, 6));
      const auto channelCount = static_cast<uint32_t>(numberArgument(args, count, 7));
      std::vector<TextBlock> blocks;
      for (uint32_t index = 8; index < count; index += 2)
      {
         blocks.push_back({numberArgument(args, count, index), std::string(stringArgument(args, count, index + 1))});
      }
      returnObject(result, new TextToSpeechJob(installedModel("text-to-speech", root, token), device,
                                               cacheEnabled ? cacheFolder : std::string{}, voice, language,
                                               channelCount, std::move(blocks)));
      return EXT_STATUS_OK;
   }
   return EXT_STATUS_UNKNOWN_CALL;
}
} // namespace openvino_audacity
