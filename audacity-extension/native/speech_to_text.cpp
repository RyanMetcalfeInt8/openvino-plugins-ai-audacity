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
#include <openvino/openvino.hpp>

#include "audio.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"
#include "model_manager/path_utils.h"
#include "speech_to_text/asr_runner.h"
#include "utils/perf_log.h"

namespace openvino_audacity
{
namespace
{
constexpr double ASR_RATE = 16000.0;

class SpeechToTextJob final : public Job
{
 public:
   SpeechToTextJob(std::shared_ptr<AudioData> input, InstalledModel model, std::string device, std::string cache,
                   ov_asr::Options options)
       : mInput(std::move(input)), mModel(std::move(model)), mDevice(std::move(device)), mCache(std::move(cache)),
         mOptions(std::move(options))
   {
      if (!mInput || !mModel.definition || mInput->channelCount != 1 || mInput->sampleRate != ASR_RATE ||
          mDevice.empty() || (mOptions.task != "transcribe" && mOptions.task != "translate"))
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

      std::optional<ov::genai::ASRPipeline> loaded;
      {
         ov_perf::LoadScope load("Speech recognition model [" + mDevice + "]");
         loaded.emplace(mModel.path, mDevice, properties);
      }
      ov::genai::ASRPipeline &pipeline = *loaded;
      if (cancelled())
      {
         return;
      }

      // The generation settings, whole-selection and VAD transcription, progress and cancelling are shared with the
      // Audacity 3 plugin: speech_to_text/asr_runner.h
      ov_asr::Callbacks callbacks;
      callbacks.progress = [this](double progress) { setProgress(std::min(0.95, progress)); };
      callbacks.cancelled = [this] { return cancelled(); };
      const auto labels = ov_asr::Transcribe(pipeline, *mInput->samples[0], mOptions, callbacks);
      if (cancelled())
      {
         return;
      }
      for (const auto &label : labels)
      {
         addTextRange(label.start_ts, label.end_ts, label.text);
      }
      setProgress(1.0);
   }

 private:
   std::shared_ptr<AudioData> mInput;
   InstalledModel mModel;
   std::string mDevice;
   std::string mCache;
   ov_asr::Options mOptions;
};

} // namespace

double speechToTextSampleRate()
{
   return ASR_RATE;
}

Job *createSpeechToTextJob(std::shared_ptr<AudioData> input, const std::string &root, const std::string &model,
                           const std::string &device, const std::string &cacheFolder, bool cacheEnabled,
                           const std::string &task, const std::string &language, const std::string &initialPrompt,
                           const std::string &hotwords, bool useVad, double vadEndSilenceMs, double vadMaxSegmentMs,
                           double vadThreshold)
{
   ov_asr::Options options;
   options.device = device;
   options.task = task;
   options.language = language == "auto" ? std::string{} : language;
   options.initial_prompt = initialPrompt;
   options.hotwords = hotwords;

   if (useVad)
   {
      if (!ov_asr::VadSupported())
      {
         throw std::runtime_error("Voice Activity Detection isn't available in this build of the extension");
      }
      if (!(vadEndSilenceMs >= 100.0 && vadEndSilenceMs <= 5000.0) ||
          !(vadMaxSegmentMs >= 1000.0 && vadMaxSegmentMs <= 30000.0) || !(vadThreshold >= 0.0 && vadThreshold <= 1.0))
      {
         throw std::invalid_argument("The voice activity detection settings are out of range");
      }

      const auto vadModels = installedModels("voice-activity-detection", root);
      if (vadModels.empty())
      {
         throw std::runtime_error("Voice Activity Detection is enabled, but no VAD model is installed");
      }

      ov_asr::VadOptions vad;
      vad.model_path = toUtf8(vadModels.front().path);
      vad.max_end_silence_ms = static_cast<size_t>(vadEndSilenceMs);
      vad.max_segment_ms = static_cast<size_t>(vadMaxSegmentMs);
      vad.speech_noise_threshold = vadThreshold;
      options.vad = std::move(vad);
   }
   return new SpeechToTextJob(std::move(input), installedModel("speech-to-text", root, model), device,
                              cacheEnabled ? cacheFolder : std::string{}, std::move(options));
}
} // namespace openvino_audacity
