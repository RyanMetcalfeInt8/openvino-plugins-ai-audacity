// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "speech_to_text.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <openvino/genai/automatic_speech_recognition/pipeline.hpp>
#include <openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp>
#include <openvino/openvino.hpp>

#include "audio.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"

namespace openvino_audacity
{
namespace
{
constexpr double ASR_RATE = 16000.0;

struct VadParams
{
   size_t maxEndSilenceMs = 800;
   size_t maxSegmentMs = 20000;
   double speechNoiseThreshold = 0.6;
};

class SpeechToTextJob;

class AsrStreamer final : public ov::genai::StreamerBase
{
 public:
   explicit AsrStreamer(SpeechToTextJob &job);

   ov::genai::StreamingStatus write(int64_t) override;
   ov::genai::StreamingStatus write(const std::vector<int64_t> &) override;
   void end() override;

 private:
   SpeechToTextJob &mJob;
};

class SpeechToTextJob final : public Job
{
 public:
   SpeechToTextJob(std::shared_ptr<AudioData> input, InstalledModel model, std::string device, std::string cache,
                   std::string task, std::string language, std::string initialPrompt, std::string hotwords,
                   std::optional<InstalledModel> vadModel, VadParams vadParams)
       : mInput(std::move(input)), mModel(std::move(model)), mDevice(std::move(device)), mCache(std::move(cache)),
         mTask(std::move(task)), mLanguage(std::move(language)), mInitialPrompt(std::move(initialPrompt)),
         mHotwords(std::move(hotwords)), mVadModel(std::move(vadModel)), mVadParams(vadParams)
   {
      if (!mInput || !mModel.definition || mInput->channelCount != 1 || mInput->sampleRate != ASR_RATE ||
          mDevice.empty() || (mTask != "transcribe" && mTask != "translate"))
      {
         throw std::invalid_argument("Invalid Speech-to-Text job");
      }
   }

   void run() override
   {
      ov::AnyMap properties;
      if (!mCache.empty() && mDevice != "CPU")
      {
         properties = {ov::cache_dir(mCache)};
      }

      ov::genai::ASRPipeline pipeline(mModel.path, mDevice, properties);
      if (cancelled())
      {
         return;
      }

      auto config = pipeline.get_generation_config();
      config.max_new_tokens = std::numeric_limits<size_t>::max();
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

      if (mVadModel)
      {
         // Label times come exclusively from VAD, so the model's own timestamps aren't needed.
         config.return_timestamps = false;
         runWithVad(pipeline, config);
      }
      else
      {
         config.return_timestamps = true;
         runWholeSelection(pipeline, config);
      }
      if (!cancelled())
      {
         setProgress(1.0);
      }
   }

   ov::genai::StreamingStatus onTokens()
   {
      if (!mPerSegmentProgress)
      {
         const size_t windows = std::max<size_t>(1, (mInput->samples[0]->size() + 30 * 16000 - 1) / (30 * 16000));
         setProgress(std::min(0.95, static_cast<double>(++mCallbacks) / windows));
      }
      return cancelled() ? ov::genai::StreamingStatus::CANCEL : ov::genai::StreamingStatus::RUNNING;
   }

 private:
   // Transcribe the entire selection in one call. Labels come from the model's own timestamps.
   void runWholeSelection(ov::genai::ASRPipeline &pipeline, const ov::genai::ASRGenerationConfig &config)
   {
      auto streamer = std::make_shared<AsrStreamer>(*this);
      auto result = pipeline.generate(*mInput->samples[0], config, streamer);
      if (cancelled())
      {
         return;
      }
      if (result.chunks && !result.chunks->empty())
      {
         for (const auto &chunk : result.chunks->front())
         {
            const double end = chunk.end_ts < 0.0F ? chunk.start_ts : chunk.end_ts;
            addTextRange(chunk.start_ts, end, chunk.text);
         }
      }
      else if (!result.texts.empty())
      {
         addTextRange(0.0, static_cast<double>(mInput->samples[0]->size()) / ASR_RATE, result.texts[0]);
      }
   }

   // Run VAD first, then transcribe each detected speech segment separately. Labels come from
   // the VAD timestamps.
   void runWithVad(ov::genai::ASRPipeline &pipeline, const ov::genai::ASRGenerationConfig &config)
   {
      const auto &samples = *mInput->samples[0];

      std::vector<ov::genai::SpeechTimestamp> segments;
      {
         ov::genai::VAD vad(mVadModel->path, "CPU");
         auto results =
            vad.get_speech_timestamps(samples, ov::genai::max_end_silence_time_ms(mVadParams.maxEndSilenceMs),
                                      ov::genai::max_single_segment_time_ms(mVadParams.maxSegmentMs),
                                      ov::genai::speech_noise_threshold(mVadParams.speechNoiseThreshold));
         if (!results.empty())
         {
            segments = std::move(results.front());
         }
      }

      // Each segment is a separate generate() call, so progress is tracked per segment.
      mPerSegmentProgress = true;
      auto streamer = std::make_shared<AsrStreamer>(*this);
      for (size_t index = 0; index < segments.size(); ++index)
      {
         if (cancelled())
         {
            return;
         }
         const auto &segment = segments[index];
         size_t first = static_cast<size_t>(std::max(0.0, segment.start_ts) * ASR_RATE);
         size_t last = static_cast<size_t>(std::max(0.0, segment.end_ts) * ASR_RATE);
         first = std::min(first, samples.size());
         last = std::min(last, samples.size());
         if (last <= first)
         {
            continue;
         }

         const std::vector<float> audio(samples.begin() + first, samples.begin() + last);
         auto result = pipeline.generate(audio, config, streamer);
         if (cancelled())
         {
            return;
         }

         std::string text = result.texts.empty() ? std::string{} : result.texts.front();
         const auto begin = text.find_first_not_of(" \t\r\n");
         if (begin != std::string::npos)
         {
            text = text.substr(begin, text.find_last_not_of(" \t\r\n") - begin + 1);
            addTextRange(segment.start_ts, std::max(segment.start_ts, segment.end_ts), std::move(text));
         }
         setProgress(0.95 * static_cast<double>(index + 1) / static_cast<double>(segments.size()));
      }
   }

   std::shared_ptr<AudioData> mInput;
   InstalledModel mModel;
   std::string mDevice;
   std::string mCache;
   std::string mTask;
   std::string mLanguage;
   std::string mInitialPrompt;
   std::string mHotwords;
   std::optional<InstalledModel> mVadModel;
   VadParams mVadParams;
   bool mPerSegmentProgress = false;
   size_t mCallbacks = 0;
};

AsrStreamer::AsrStreamer(SpeechToTextJob &job) : mJob(job) {}

ov::genai::StreamingStatus AsrStreamer::write(int64_t)
{
   return mJob.onTokens();
}

ov::genai::StreamingStatus AsrStreamer::write(const std::vector<int64_t> &)
{
   return mJob.onTokens();
}

void AsrStreamer::end() {}

std::shared_ptr<AudioData> audioDataArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   return nativeObject<NativeAudio>(argument(args, count, index, EXT_VALUE_OBJECT).as_object, NativeObject::Kind::Audio)
      .data();
}
} // namespace

int32_t dispatchSpeechToText(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (call != "speechToText.create")
   {
      return EXT_STATUS_UNKNOWN_CALL;
   }
   // Arguments: input, modelRoot, model, device, cacheFolder, cacheEnabled, task, language, initialPrompt,
   // hotwords, useVad, vadMaxEndSilenceMs, vadMaxSegmentMs, vadSpeechNoiseThreshold
   if (count != 14)
   {
      return EXT_STATUS_INVALID_ARGUMENT;
   }
   const std::string root(stringArgument(args, count, 1));
   const std::string token(stringArgument(args, count, 2));
   const std::string device(stringArgument(args, count, 3));
   const std::string cacheFolder(stringArgument(args, count, 4));
   const bool cacheEnabled = boolArgument(args, count, 5);

   VadParams vadParams;
   std::optional<InstalledModel> vadModel;
   if (boolArgument(args, count, 10))
   {
      const double endSilence = numberArgument(args, count, 11);
      const double maxSegment = numberArgument(args, count, 12);
      const double threshold = numberArgument(args, count, 13);
      if (!(endSilence >= 100.0 && endSilence <= 5000.0) || !(maxSegment >= 1000.0 && maxSegment <= 30000.0) ||
          !(threshold >= 0.0 && threshold <= 1.0))
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      vadParams.maxEndSilenceMs = static_cast<size_t>(endSilence);
      vadParams.maxSegmentMs = static_cast<size_t>(maxSegment);
      vadParams.speechNoiseThreshold = threshold;

      const auto vadModels = installedModels("voice-activity-detection", root);
      if (vadModels.empty())
      {
         throw std::runtime_error("Voice Activity Detection is enabled, but no VAD model is installed");
      }
      vadModel = vadModels.front();
   }

   returnObject(result, new SpeechToTextJob(audioDataArgument(args, count, 0),
                                            installedModel("speech-to-text", root, token), device,
                                            cacheEnabled ? cacheFolder : std::string{},
                                            std::string(stringArgument(args, count, 6)),
                                            std::string(stringArgument(args, count, 7)),
                                            std::string(stringArgument(args, count, 8)),
                                            std::string(stringArgument(args, count, 9)), std::move(vadModel), vadParams));
   return EXT_STATUS_OK;
}
} // namespace openvino_audacity
