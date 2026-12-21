// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "noise_suppression.h"
#include "path_utils.h"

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
#include <torch/torch.h>

#include "audio.h"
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
      ov_deepfilternet::DeepFilter filter(toUtf8(mModel.path), mDevice, selection, cache);
      auto output = std::make_shared<AudioData>(mInput->channelCount, mInput->sampleRate);

      for (size_t channel = 0; channel < mInput->channelCount; ++channel)
      {
         if (cancelled())
         {
            return;
         }
         auto &input = *mInput->samples[channel];
         auto tensor = torch::from_blob(input.data(), {1, static_cast<int64_t>(input.size())});
         const std::optional<float> attenuation =
            mAttenuation == 100.0 ? std::nullopt : std::optional<float>(static_cast<float>(mAttenuation));
         ProgressContext context{this, channel};
         auto filtered = filter.filter(tensor, attenuation, 20.0F, mPostFilter, reportDeepFilterProgress, &context);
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

   void runDenseUnet()
   {
      ov::Core core;
      if (!mCache.empty())
      {
         core.set_property(ov::cache_dir(mCache));
      }
      const auto modelPath = mModel.path / "noise-suppression-denseunet-ll-0001.xml";
      auto compiled = core.compile_model(core.read_model(toUtf8(modelPath)), mDevice);
      auto output = std::make_shared<AudioData>(mInput->channelCount, mInput->sampleRate);

      for (size_t channel = 0; channel < mInput->channelCount; ++channel)
      {
         if (!filterDenseUnet(compiled, *mInput->samples[channel], *output->samples[channel], channel))
         {
            return;
         }
      }

      setProgress(1.0);
      addOutput({}, std::move(output));
   }

   bool filterDenseUnet(ov::CompiledModel &compiled, const std::vector<float> &input, std::vector<float> &output,
                        size_t channel)
   {
      auto request = compiled.create_infer_request();
      const auto inputs = compiled.inputs();
      const auto outputs = compiled.outputs();
      std::vector<std::pair<std::string, std::string>> states;
      for (const auto &port : inputs)
      {
         const std::string inputName = port.get_any_name();
         if (inputName.find("inp_state_") == std::string::npos)
         {
            continue;
         }
         std::string outputName = inputName;
         outputName.replace(0, 3, "out");
         if (std::none_of(outputs.begin(), outputs.end(), [&](const ov::Output<const ov::Node> &candidate)
                          { return candidate.get_any_name() == outputName; }))
         {
            throw std::runtime_error("Noise suppression model has an unmatched state");
         }
         states.emplace_back(inputName, outputName);
      }
      if (states.empty())
      {
         throw std::runtime_error("Noise suppression model has no state inputs");
      }

      const auto inputShape = compiled.input("input").get_shape();
      if (inputShape.size() < 2 || inputShape[1] == 0)
      {
         throw std::runtime_error("Noise suppression model has an invalid input shape");
      }
      const size_t blockSize = inputShape[1];
      request.infer();
      int delay = 0;
      if (std::any_of(outputs.begin(), outputs.end(),
                      [](const ov::Output<const ov::Node> &port) { return port.get_any_name() == "delay"; }))
      {
         delay = request.get_tensor("delay").data<int>()[0];
      }

      const size_t iterations = 1 + ((input.size() + std::max(delay, 0)) / blockSize);
      std::vector<float> paddedInput(blockSize * iterations);
      std::copy(input.begin(), input.end(), paddedInput.begin());
      std::vector<float> paddedOutput(paddedInput.size());

      for (size_t iteration = 0; iteration < iterations; ++iteration)
      {
         if (cancelled())
         {
            return false;
         }
         request.set_tensor("input",
                            ov::Tensor(ov::element::f32, inputShape, paddedInput.data() + iteration * blockSize));
         for (const auto &[inputName, outputName] : states)
         {
            if (iteration == 0)
            {
               ov::Tensor state(ov::element::f32, compiled.input(inputName).get_shape());
               std::memset(state.data(), 0, state.get_byte_size());
               request.set_tensor(inputName, state);
            }
            else
            {
               request.set_tensor(inputName, request.get_tensor(outputName));
            }
         }
         request.infer();
         std::memcpy(paddedOutput.data() + iteration * blockSize, request.get_tensor("output").data<float>(),
                     blockSize * sizeof(float));
         setProgress((static_cast<double>(channel) + static_cast<double>(iteration + 1) / iterations) /
                     mInput->channelCount);
      }

      output.assign(paddedOutput.begin(), paddedOutput.begin() + input.size());
      return true;
   }

   std::shared_ptr<AudioData> mInput;
   InstalledModel mModel;
   std::string mDevice;
   std::string mCache;
   double mAttenuation = 100.0;
   bool mPostFilter = false;
};

std::shared_ptr<AudioData> audioDataArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   return nativeObject<NativeAudio>(argument(args, count, index, EXT_VALUE_OBJECT).as_object, NativeObject::Kind::Audio)
      .data();
}
} // namespace

int32_t dispatchNoiseSuppression(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (call == "noise.sampleRate")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnNumber(result, stringArgument(args, count, 0) == "noise_suppression_denseunet" ? DENSE_UNET_RATE : DEEP_FILTER_RATE);
      return EXT_STATUS_OK;
   }
   if (call == "noise.create")
   {
      if (count != 8)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const std::string root(stringArgument(args, count, 1));
      const std::string token(stringArgument(args, count, 2));
      const std::string device(stringArgument(args, count, 3));
      const std::string cacheFolder(stringArgument(args, count, 4));
      const bool cacheEnabled = boolArgument(args, count, 5);
      const double attenuation = numberArgument(args, count, 6);
      const bool postFilter = boolArgument(args, count, 7);
      const std::string cache = cacheEnabled && device != "CPU" ? cacheFolder : std::string{};
      returnObject(result, new NoiseSuppressionJob(audioDataArgument(args, count, 0),
                                                   installedModel("noise-suppression", root, token), device, cache,
                                                   attenuation, postFilter));
      return EXT_STATUS_OK;
   }
   return EXT_STATUS_UNKNOWN_CALL;
}
} // namespace openvino_audacity
