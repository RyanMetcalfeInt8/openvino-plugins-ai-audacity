// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "dfnet_model.h"
#include "dsp/fft.h"

namespace ov_deepfilternet
{
   class DeepFilter
   {
   public:

      DeepFilter(std::string model_folder,
         std::string device,
         ModelSelection model_selection = ModelSelection::DEEPFILTERNET2,
         std::optional<std::string> openvino_cache_dir = {},
         int64_t sr = 48000,
         int64_t fft_size = 960,
         int64_t hop_size = 480,
         int64_t nb_bands = 32,
         int64_t min_nb_freqs = 2,
         int64_t nb_df = 96,
         double alpha = 0.99);

      // Used to subscribe to progress updates. This function can return false to
      // cancel. In that case, 'filter' will return an empty wav.
      typedef bool (*ProgressCallbackFunc)(float perc_complete, //<- range 0 to 1
         void* user);

      // Filters one channel of audio (sample rate 'sr'). The result has the same length.
      std::shared_ptr<std::vector<float>> filter(const float* noisy_audio, size_t sample_count,
         std::optional<float> atten_lim_db = {}, float normalize_atten_lim = 20, bool df3_post_filter = false,
         ProgressCallbackFunc callback = nullptr, void* callback_user = nullptr);

   private:

      using Complex = std::complex<float>;

      // One chunk of exactly num_static_hops() - 2 hops of audio.
      std::shared_ptr<std::vector<float>> forward(const std::vector<float>& noisy_audio, bool pad, std::optional<float> atten_lim_db,
         float normalize_atten_lim, bool df3_post_filter);

      // STFT of the padded audio, and the ERB and unit-normalized spectral features the network takes.
      void _df_features(const std::vector<float>& audio, std::vector<Complex>& spec, std::vector<float>& erb_feat,
         std::vector<Complex>& spec_feat);

      // ISTFT with overlap-add of all frames.
      std::vector<float> _synthesis_time(const std::vector<Complex>& spec);

      int64_t _fft_size;
      int64_t _frame_size;
      int64_t _freq_size;
      float _wnorm;
      int64_t _sr;
      int64_t _min_nb_freqs;
      int64_t _nb_df;
      int64_t _n_erb_features;
      float _alpha;

      std::vector<double> _mean_norm_init;
      std::vector<double> _unit_norm_init;

      std::vector<float> _window;
      std::vector<int64_t> _erb_widths;

      ov_dsp::RealFft _fft;

      std::shared_ptr< DFNetModel > _dfnet;
   };
}
