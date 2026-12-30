// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// The Open Model Zoo noise suppression networks (noise-suppression-denseunet-ll-0001): they work on small blocks of audio
// and carry their state from one block to the next. Shared by every host (Audacity 3, Audacity 4); no Audacity types.

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <openvino/openvino.hpp>

namespace ov_noise_suppression
{
   class DenseUnet
   {
   public:

      // 'model_path' is the .xml file. 'cache_dir' may be empty.
      DenseUnet(const std::string& model_path, const std::string& device, const std::string& cache_dir = "");

      // The sample rate that the audio needs to have (reported by the model; 16000 Hz).
      int sample_rate() const { return _sample_rate; }

      // Return false to cancel.
      typedef bool (*ProgressCallbackFunc)(float perc_complete, //<- range 0 to 1
         void* user);

      // Filters one channel (at sample_rate()). 'output' gets num_samples samples. Returns false if cancelled.
      bool filter(const float* input, size_t num_samples, std::vector<float>& output,
         ProgressCallbackFunc callback = nullptr, void* callback_user = nullptr);

   private:

      std::shared_ptr<ov::Core> _core;
      ov::CompiledModel _compiled_model;
      int _sample_rate = 16000;
   };
}
