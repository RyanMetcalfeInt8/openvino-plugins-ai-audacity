// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "whisper.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <openvino/genai/whisper_pipeline.hpp>
#include <openvino/openvino.hpp>

#include "audio.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"

namespace openvino_audacity
{
namespace
{
constexpr double WHISPER_RATE = 16000.0;

class WhisperJob;

class WhisperStreamer final : public ov::genai::StreamerBase
{
 public:
   explicit WhisperStreamer(WhisperJob &job);

   ov::genai::StreamingStatus write(int64_t) override;
   ov::genai::StreamingStatus write(const std::vector<int64_t> &) override;
   void end() override;

 private:
   WhisperJob &mJob;
};

class WhisperJob final : public Job
{
 public:
   WhisperJob(std::shared_ptr<AudioData> input, InstalledModel model, std::string device, std::string cache,
              std::string task, std::string language, std::string initialPrompt, std::string hotwords)
       : mInput(std::move(input)), mModel(std::move(model)), mDevice(std::move(device)), mCache(std::move(cache)),
         mTask(std::move(task)), mLanguage(std::move(language)), mInitialPrompt(std::move(initialPrompt)),
         mHotwords(std::move(hotwords))
   {
      if (!mInput || !mModel.definition || mInput->channelCount != 1 || mInput->sampleRate != WHISPER_RATE ||
          mDevice.empty() || (mTask != "transcribe" && mTask != "translate"))
      {
         throw std::invalid_argument("Invalid Whisper job");
      }
   }

   void run() override
   {
      ov::AnyMap properties;
      if (!mCache.empty() && mDevice != "CPU")
      {
         properties = {ov::cache_dir(mCache)};
      }

      ov::genai::WhisperPipeline pipeline(mModel.path, mDevice, properties);
      if (cancelled())
      {
         return;
      }

      auto config = pipeline.get_generation_config();
      config.max_new_tokens = std::numeric_limits<size_t>::max();
      config.return_timestamps = true;
      if (config.is_multilingual)
      {
         config.task = mTask;
         if (mLanguage != "auto")
         {
            config.language = mLanguage;
         }
      }
      if (mDevice != "NPU")
      {
         if (!mInitialPrompt.empty())
         {
            config.initial_prompt = mInitialPrompt;
         }
         if (!mHotwords.empty())
         {
            config.hotwords = mHotwords;
         }
      }

      auto streamer = std::make_shared<WhisperStreamer>(*this);
      auto result = pipeline.generate(*mInput->samples[0], config, streamer);
      if (cancelled())
      {
         return;
      }
      if (result.chunks)
      {
         for (const auto &chunk : *result.chunks)
         {
            const double end = chunk.end_ts < 0.0F ? chunk.start_ts : chunk.end_ts;
            addTextRange(chunk.start_ts, end, chunk.text);
         }
      }
      else if (!result.texts.empty())
      {
         addTextRange(0.0, static_cast<double>(mInput->samples[0]->size()) / WHISPER_RATE, result.texts[0]);
      }
      setProgress(1.0);
   }

   ov::genai::StreamingStatus onTokens()
   {
      const size_t windows = std::max<size_t>(1, (mInput->samples[0]->size() + 30 * 16000 - 1) / (30 * 16000));
      setProgress(std::min(0.95, static_cast<double>(++mCallbacks) / windows));
      return cancelled() ? ov::genai::StreamingStatus::CANCEL : ov::genai::StreamingStatus::RUNNING;
   }

 private:
   std::shared_ptr<AudioData> mInput;
   InstalledModel mModel;
   std::string mDevice;
   std::string mCache;
   std::string mTask;
   std::string mLanguage;
   std::string mInitialPrompt;
   std::string mHotwords;
   size_t mCallbacks = 0;
};

WhisperStreamer::WhisperStreamer(WhisperJob &job) : mJob(job) {}

ov::genai::StreamingStatus WhisperStreamer::write(int64_t)
{
   return mJob.onTokens();
}

ov::genai::StreamingStatus WhisperStreamer::write(const std::vector<int64_t> &)
{
   return mJob.onTokens();
}

void WhisperStreamer::end() {}

std::shared_ptr<AudioData> audioDataArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   return nativeObject<NativeAudio>(argument(args, count, index, EXT_VALUE_OBJECT).as_object, NativeObject::Kind::Audio)
      .data();
}
} // namespace

int32_t dispatchWhisper(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (call != "whisper.create")
   {
      return EXT_STATUS_UNKNOWN_CALL;
   }
   if (count != 10)
   {
      return EXT_STATUS_INVALID_ARGUMENT;
   }
   const std::string root(stringArgument(args, count, 1));
   const std::string token(stringArgument(args, count, 2));
   const std::string device(stringArgument(args, count, 3));
   const std::string cacheFolder(stringArgument(args, count, 4));
   const bool cacheEnabled = boolArgument(args, count, 5);
   returnObject(result,
                new WhisperJob(audioDataArgument(args, count, 0), installedModel("whisper", root, token), device,
                               cacheEnabled ? cacheFolder : std::string{}, std::string(stringArgument(args, count, 6)),
                               std::string(stringArgument(args, count, 7)), std::string(stringArgument(args, count, 8)),
                               std::string(stringArgument(args, count, 9))));
   return EXT_STATUS_OK;
}
} // namespace openvino_audacity
