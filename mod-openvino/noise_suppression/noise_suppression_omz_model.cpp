// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only
#include "noise_suppression_omz_model.h"

NoiseSuppressionOMZModel::NoiseSuppressionOMZModel(std::string model_path, std::string device, std::string cache_dir)
   : _denoiser(model_path, device, cache_dir)
{
}

bool NoiseSuppressionOMZModel::run(std::shared_ptr<WaveChannel> pChannel, sampleCount start, size_t total_samples, ProgressCallbackFunc callback, void* callback_user)
{
   Floats entire_input{ total_samples };
   bool bOkay = pChannel->GetFloats(entire_input.get(), start, total_samples);
   if (!bOkay)
   {
      throw std::runtime_error("Unable to get " + std::to_string(total_samples) + " samples.");
   }

   // The filtering itself is shared with the Audacity 4 extension, see denseunet.h
   std::vector<float> output;
   if (!_denoiser.filter(entire_input.get(), total_samples, output, callback, callback_user))
   {
      // cancelled
      return false;
   }

   bool ret = pChannel->Set((samplePtr)output.data(), floatSample, start, total_samples);
   if (!ret)
   {
      throw std::runtime_error("WaveTrack::Set failed for " + std::to_string(total_samples) + " samples.");
   }

   return ret;
}
