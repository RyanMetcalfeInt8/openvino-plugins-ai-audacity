// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "super_resolution.h"
#include "model_manager/path_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "audio.h"
#include "audio_sr/audio_sr.h"
#include "audio_sr/audiosr_runner.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"

namespace openvino_audacity
{
namespace
{
constexpr double AUDIO_SR_RATE = 48000.0;

class SuperResolutionJob final : public Job
{
 public:
   SuperResolutionJob(std::shared_ptr<AudioData> input, InstalledModel model, std::string encoderDevice,
                      std::string diffusionDevice, std::string decoderDevice, std::string cache, bool fiveSecondChunks,
                      int steps, double guidance, int64_t seed, bool normalizeRms)
       : mInput(std::move(input)), mModel(std::move(model)), mEncoderDevice(std::move(encoderDevice)),
         mDiffusionDevice(std::move(diffusionDevice)), mDecoderDevice(std::move(decoderDevice)),
         mCache(std::move(cache)), mFiveSecondChunks(fiveSecondChunks), mSteps(steps), mGuidance(guidance), mSeed(seed),
         mNormalizeRms(normalizeRms)
   {
      if (!mInput || !mModel.definition || mInput->sampleRate != AUDIO_SR_RATE || mEncoderDevice.empty() ||
          mDiffusionDevice.empty() || mDecoderDevice.empty() || mSteps < 1 || mSteps > 100 ||
          !std::isfinite(mGuidance) || mGuidance < 1.0 || mGuidance > 10.0)
      {
         throw std::invalid_argument("Invalid super resolution job");
      }
   }

   void run() override
   {
      const auto modelSelection =
         mModel.definition->token == "super_resolution_speech_fp16" ? ov_audiosr::AudioSRModel::SPEECH : ov_audiosr::AudioSRModel::BASIC;
      const auto chunkSize =
         mFiveSecondChunks ? ov_audiosr::AudioSRModelChunkSize::FIVE_SEC : ov_audiosr::AudioSRModelChunkSize::TEN_SEC;
      ov_audiosr::AudioSR audioSr(toUtf8(mModel.path), mEncoderDevice, mDiffusionDevice, mDecoderDevice, modelSelection,
                                  chunkSize, mCache);
      if (cancelled())
      {
         return;
      }

      auto output = std::make_shared<AudioData>(mInput->channelCount, AUDIO_SR_RATE);
      mTotalSteps = std::max<size_t>(
         1, mInput->channelCount * ov_audiosr::TotalSteps(mInput->samples[0]->size(), audioSr.nchunk_samples(), mSteps));

      for (size_t channel = 0; channel < mInput->channelCount; ++channel)
      {
         if (!processChannel(audioSr, *mInput->samples[channel], *output->samples[channel]))
         {
            return;
         }
      }

      setProgress(1.0);
      addOutput("Super Resolution", std::move(output));
   }

 private:
   static bool reportStep(int, void *context)
   {
      auto &job = *static_cast<SuperResolutionJob *>(context);
      ++job.mCompletedSteps;
      job.setProgress(static_cast<double>(job.mCompletedSteps) / job.mTotalSteps);
      return !job.cancelled();
   }

   bool processChannel(ov_audiosr::AudioSR &audioSr, const std::vector<float> &input, std::vector<float> &output)
   {
      ov_audiosr::RunOptions options;
      options.unconditional_guidance_scale = mGuidance;
      options.ddim_steps = mSteps;
      options.seed = mSeed;
      options.normalize_rms = mNormalizeRms;
      ov_audiosr::CallbackParams callback{reportStep, this};
      return ov_audiosr::RunAudioSR(audioSr, input.data(), input.size(), options, output, callback) && !cancelled();
   }

   std::shared_ptr<AudioData> mInput;
   InstalledModel mModel;
   std::string mEncoderDevice;
   std::string mDiffusionDevice;
   std::string mDecoderDevice;
   std::string mCache;
   bool mFiveSecondChunks = false;
   int mSteps = 50;
   double mGuidance = 3.5;
   int64_t mSeed = 42;
   bool mNormalizeRms = true;
   size_t mTotalSteps = 1;
   size_t mCompletedSteps = 0;
};

} // namespace

double superResolutionSampleRate()
{
   return AUDIO_SR_RATE;
}

Job *createSuperResolutionJob(std::shared_ptr<AudioData> input, const std::string &root, const std::string &model,
                              const std::string &encoder, const std::string &diffusion, const std::string &decoder,
                              const std::string &cacheFolder, bool cacheEnabled, bool fiveSecondChunks, int steps,
                              double guidance, int64_t seed, bool normalizeRms)
{
   return new SuperResolutionJob(std::move(input), installedModel("super-resolution", root, model), encoder, diffusion,
                                 decoder, cacheEnabled ? cacheFolder : std::string{}, fiveSecondChunks, steps,
                                 guidance, seed, normalizeRms);
}
} // namespace openvino_audacity
