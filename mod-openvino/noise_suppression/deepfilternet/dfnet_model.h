// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <complex>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <openvino/openvino.hpp>

namespace ov_deepfilternet
{
   enum class ModelSelection
   {
      DEEPFILTERNET2,
      DEEPFILTERNET3,
   };

   // The three OpenVINO networks of DeepFilterNet (encoder, ERB decoder, deep-filtering decoder) and the glue between
   // them: ERB mask, multi-frame deep filtering and, for DeepFilterNet3, the post-filter. All data are flat arrays,
   // frame by frame: spec[t * freqs + f], feat_erb[t * bands + b], feat_spec[t * nb_df + f].
   class DFNetModel
   {
   public:

      // erb_widths: the number of frequency bins of each ERB band (their sum is the number of STFT bins).
      DFNetModel(std::string model_folder,
         std::string device,
         ModelSelection model_selection,
         std::optional<std::string> openvino_cache_dir,
         const std::vector<int64_t>& erb_widths,
         int64_t lookahead = 2, int64_t nb_df = 96);

      // Returns the enhanced spectrum, same layout as 'spec'. All inputs must have num_static_hops() frames.
      std::vector<std::complex<float>> forward(const std::vector<std::complex<float>>& spec,
         const std::vector<float>& feat_erb, const std::vector<std::complex<float>>& feat_spec,
         bool post_filter = false);

      int64_t num_static_hops() const
      {
         return _num_hops;
      };

   private:

      ov::InferRequest _infer_request_enc;
      ov::InferRequest _infer_request_erb_dec;
      ov::InferRequest _infer_request_df_dec;
      std::shared_ptr< ov::Core > _core;

      std::vector<int64_t> _erb_band_of_freq; // the ERB band each STFT bin belongs to
      int64_t _num_erb_bands;
      int64_t _num_freqs;
      int64_t _lookahead;
      int64_t _nb_df;
      int64_t _df_order = 5; // taps of the deep filter

      int64_t _num_hops;

      bool _bDF3;
   };
}
