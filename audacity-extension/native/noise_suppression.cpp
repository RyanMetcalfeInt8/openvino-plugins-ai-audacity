// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "noise_suppression.h"
#include "model_manager/path_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <openvino/openvino.hpp>

#include "audio.h"
#include "noise_suppression/denseunet.h"
#include "utils/perf_log.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"
#include "noise_suppression/deepfilternet/deepfilter.h"

namespace openvino_audacity
{
namespace
{
constexpr double DEEP_FILTER_RATE = 48000.0;
constexpr double DENSE_UNET_RATE = 16000.0;

class NoiseSuppressionJob final : public Job
{
 public:
   NoiseSuppressionJob(std::shared_ptr<AudioData> input, InstalledModel model, std::string device, std::string cache,
                       double attenuation, bool postFilter)
       : mInput(std::move(input)), mModel(std::move(model)), mDevice(std::move(device)), mCache(std::move(cache)),
         mAttenuation(attenuation), mPostFilter(postFilter)
   {
      if (!mInput || !mModel.definition || mDevice.empty() || !std::isfinite(mAttenuation) || mAttenuation < 0.0 ||
          mAttenuation > 100.0)
      {
         throw std::invalid_argument("Invalid noise suppression job");
      }
      const double requiredRate = mModel.definition->token == "noise_suppression_denseunet" ? DENSE_UNET_RATE : DEEP_FILTER_RATE;
      if (mInput->sampleRate != requiredRate)
      {
         throw std::invalid_argument("Unexpected noise suppression sample rate");
      }
   }

   void run() override
   {
      if (mModel.definition->token == "noise_suppression_denseunet")
      {
         runDenseUnet();
      }
      else
      {
         runDeepFilter();
      }
   }

 private:
   struct ProgressContext
   {
      NoiseSuppressionJob *job = nullptr;
      size_t channel = 0;
   };

   static bool reportDeepFilterProgress(float progress, void *context)
   {
      auto &state = *static_cast<ProgressContext *>(context);
      state.job->setProgress((static_cast<double>(state.channel) + progress) / state.job->mInput->channelCount);
      return !state.job->cancelled();
   }

   void runDeepFilter()
   {
      const auto selection = mModel.definition->token == "noise_suppression_deepfilternet3"
                                ? ov_deepfilternet::ModelSelection::DEEPFILTERNET3
                                : ov_deepfilternet::ModelSelection::DEEPFILTERNET2;
      const std::optional<std::string> cache = mCache.empty() ? std::nullopt : std::optional<std::string>(mCache);
      std::optional<ov_deepfilternet::DeepFilter> loaded;
      {
         ov_perf::LoadScope load("DeepFilterNet [" + mDevice + "]");
         loaded.emplace(toUtf8(mModel.path), mDevice, selection, cache);
      }
      ov_deepfilternet::DeepFilter &filter = *loaded;
      auto output = std::make_shared<AudioData>(mInput->channelCount, mInput->sampleRate);

      for (size_t channel = 0; channel < mInput->channelCount; ++channel)
      {
         if (cancelled())
         {
            return;
         }
         auto &input = *mInput->samples[channel];
         const std::optional<float> attenuation =
            mAttenuation == 100.0 ? std::nullopt : std::optional<float>(static_cast<float>(mAttenuation));
         ProgressContext context{this, channel};
         auto filtered = filter.filter(input.data(), input.size(), attenuation, 20.0F, mPostFilter, reportDeepFilterProgress, &context);
         if (!filtered)
         {
            return;
         }
         if (filtered->size() != input.size())
         {
            throw std::runtime_error("Noise suppression returned unexpected audio length");
         }
         *output->samples[channel] = std::move(*filtered);
      }

      setProgress(1.0);
      addOutput({}, std::move(output));
   }

   struct DenseUnetProgress
   {
      NoiseSuppressionJob *job = nullptr;
      size_t channel = 0;
   };

   static bool reportDenseUnetProgress(float progress, void *context)
   {
      auto &state = *static_cast<DenseUnetProgress *>(context);
      state.job->setProgress((static_cast<double>(state.channel) + progress) / state.job->mInput->channelCount);
      return !state.job->cancelled();
   }

   void runDenseUnet()
   {
      ov_noise_suppression::DenseUnet filter(toUtf8(mModel.path / "noise-suppression-denseunet-ll-0001.xml"), mDevice,
                                             mCache);
      auto output = std::make_shared<AudioData>(mInput->channelCount, mInput->sampleRate);

      for (size_t channel = 0; channel < mInput->channelCount; ++channel)
      {
         DenseUnetProgress context{this, channel};
         if (!filter.filter(mInput->samples[channel]->data(), mInput->samples[channel]->size(), *output->samples[channel],
                            reportDenseUnetProgress, &context))
         {
            return;
         }
      }

      setProgress(1.0);
      addOutput({}, std::move(output));
   }

   std::shared_ptr<AudioData> mInput;
   InstalledModel mModel;
   std::string mDevice;
   std::string mCache;
   double mAttenuation = 100.0;
   bool mPostFilter = false;
};

} // namespace

double noiseSuppressionSampleRate(std::string_view model)
{
   return model == "noise_suppression_denseunet" ? DENSE_UNET_RATE : DEEP_FILTER_RATE;
}

Job *createNoiseSuppressionJob(std::shared_ptr<AudioData> input, const std::string &root, const std::string &model,
                               const std::string &device, const std::string &cacheFolder, bool cacheEnabled,
                               double attenuation, bool postFilter)
{
   const std::string cache = cacheEnabled && device != "CPU" ? cacheFolder : std::string{};
   return new NoiseSuppressionJob(std::move(input), installedModel("noise-suppression", root, model), device, cache,
                                  attenuation, postFilter);
}
} // namespace openvino_audacity
