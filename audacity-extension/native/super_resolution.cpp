// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "super_resolution.h"
#include "path_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <torch/torch.h>

#include "audio.h"
#include "audio_sr/audio_sr.h"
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
      ov_audiosr::AudioSR audioSr(toUtf8(mModel.path), mEncoderDevice, mEncoderDevice, mDiffusionDevice,
                                  mDecoderDevice, modelSelection, chunkSize, mCache);
      if (cancelled())
      {
         return;
      }

      auto output = std::make_shared<AudioData>(mInput->channelCount, AUDIO_SR_RATE);
      const size_t segmentsPerChannel = segments(mInput->samples[0]->size(), audioSr.nchunk_samples()).size();
      mTotalSteps = std::max<size_t>(1, segmentsPerChannel * mInput->channelCount * static_cast<size_t>(mSteps));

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

   static std::vector<std::pair<size_t, size_t>> segments(size_t sampleCount, size_t chunkSize)
   {
      constexpr size_t overlap = 4800;
      std::vector<std::pair<size_t, size_t>> result;
      for (size_t offset = 0; offset < sampleCount;)
      {
         if (!result.empty())
         {
            offset -= std::min(overlap, offset);
         }
         const size_t count = std::min(sampleCount - offset, chunkSize);
         result.emplace_back(offset, count);
         offset += chunkSize;
      }
      return result;
   }

   static double rms(const float *samples, size_t count)
   {
      if (count == 0)
      {
         return 0.0;
      }
      double squares = 0.0;
      for (size_t index = 0; index < count; ++index)
      {
         squares += static_cast<double>(samples[index]) * samples[index];
      }
      return std::sqrt(squares / count);
   }

   static std::vector<float> lowpass(const torch::Tensor &waveform, double cutoff)
   {
      auto samples = waveform.squeeze().contiguous();
      auto spectrum = torch::fft::rfft(samples);
      const int64_t bins = spectrum.size(0);
      const double limitedCutoff = std::clamp(cutoff, 0.0, AUDIO_SR_RATE / 2.0);
      const int64_t retained = std::clamp<int64_t>(
         static_cast<int64_t>(std::floor(limitedCutoff / (AUDIO_SR_RATE / 2.0) * (bins - 1))) + 1, 1, bins);
      if (retained < bins)
      {
         spectrum.index_put_({torch::indexing::Slice(retained, torch::indexing::None)}, 0);
      }
      auto filtered = torch::fft::irfft(spectrum, samples.size(0)).contiguous();
      std::vector<float> result(static_cast<size_t>(filtered.size(0)));
      std::memcpy(result.data(), filtered.data_ptr<float>(), result.size() * sizeof(float));
      return result;
   }

   bool processChannel(ov_audiosr::AudioSR &audioSr, const std::vector<float> &input, std::vector<float> &output)
   {
      output.resize(input.size());
      constexpr size_t overlap = 4800;
      const auto channelSegments = segments(input.size(), audioSr.nchunk_samples());
      for (size_t segmentIndex = 0; segmentIndex < channelSegments.size(); ++segmentIndex)
      {
         if (cancelled())
         {
            return false;
         }
         const auto [offset, count] = channelSegments[segmentIndex];
         ov_audiosr::Batch batch;
         audioSr.normalize_and_pad(const_cast<float *>(input.data() + offset), count, batch);
         auto filtered = lowpass(batch.waveform, batch.cutoff_freq);
         batch.waveform_lowpass = torch::from_blob(filtered.data(), {1, static_cast<int64_t>(filtered.size())});

         auto intermediate = audioSr.run_audio_sr_stage1(batch, mSeed);
         ov_audiosr::CallbackParams callback{reportStep, this};
         intermediate = audioSr.run_audio_sr_stage2(intermediate, mGuidance, mSteps, mSeed, callback);
         if (!intermediate || cancelled())
         {
            return false;
         }
         auto generated = audioSr.run_audio_sr_stage3(intermediate, batch).contiguous();
         if (generated.numel() < static_cast<int64_t>(count))
         {
            throw std::runtime_error("Super resolution returned too few samples");
         }
         auto *generatedSamples = generated.data_ptr<float>();
         if (mNormalizeRms)
         {
            const double outputRms = rms(generatedSamples, count);
            const double scale = outputRms > 0.0 ? rms(input.data() + offset, count) / outputRms : 1.0;
            for (size_t index = 0; index < count; ++index)
            {
               generatedSamples[index] = static_cast<float>(generatedSamples[index] * scale);
            }
         }

         if (segmentIndex == 0)
         {
            std::memcpy(output.data() + offset, generatedSamples, count * sizeof(float));
            continue;
         }
         const size_t crossfade = std::min(overlap, count);
         for (size_t index = 0; index < crossfade; ++index)
         {
            const float fade = static_cast<float>(index) / overlap;
            output[offset + index] = output[offset + index] * (1.0F - fade) + generatedSamples[index] * fade;
         }
         std::memcpy(output.data() + offset + crossfade, generatedSamples + crossfade,
                     (count - crossfade) * sizeof(float));
      }
      return true;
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
