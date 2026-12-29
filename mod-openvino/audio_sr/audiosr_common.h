#pragma once

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <openvino/openvino.hpp>

#include "utils/openvino_utils.h"

namespace ov_audiosr
{
   // What the models are fed with, for one chunk of audio (see AudioSR::normalize_and_pad).
   struct Batch
   {
      std::vector<float> waveform_lowpass; // the normalized, padded chunk, lowpass filtered: nchunk_samples() values
      std::vector<float> lowpass_mel;      // its log mel spectrogram, [target_frame][256]
      int64_t target_frame = 0;            // the number of mel frames (100 per second)
      double cutoff_freq = 24000.0;        // where the input's spectrum ends, in Hz
   };

   enum class AudioSRModel {
      BASIC,
      SPEECH
   };

   enum class AudioSRModelChunkSize {
      FIVE_SEC,
      TEN_SEC
   };

   struct AudioSR_Config
   {
      std::string model_folder;
      std::string first_stage_encoder_device = "CPU"; // the VAE: encoder, quant_conv, post_quant_conv, decoder
      std::string ddpm__device = "CPU";
      std::string vocoder_device = "CPU";

      AudioSRModel model_selection;
      AudioSRModelChunkSize chunk_size;

      ov::Core core;
   };

   struct CallbackParams
   {
      //return false if you want to cancel.
      typedef bool (*CallbackFunc)(int ddpm_ith_step_complete,
         void* user);

      CallbackFunc callback;
      void* user;
   };

   // The random numbers of torch.randn on the CPU (torch.Generator seeded with manual_seed), so that a seed gives the
   // numbers the original AudioSR gets from it: a Mersenne Twister, uniform floats of 24 bits, and Box-Muller in blocks
   // of 16 values (sizes of at least 16; the last 16 values are redrawn if the size is not a multiple of 16).
   class TorchRng
   {
   public:
      explicit TorchRng(uint64_t seed = 0) : _engine(static_cast<uint32_t>(seed)) {}

      void randn(float* data, size_t size)
      {
         if (size < 16)
         {
            throw std::invalid_argument("TorchRng::randn: needs at least 16 values");
         }
         for (size_t i = 0; i < size; ++i)
         {
            data[i] = uniform();
         }
         for (size_t i = 0; i + 16 <= size; i += 16)
         {
            normal_fill_16(data + i);
         }
         if (size % 16 != 0)
         {
            float* tail = data + size - 16;
            for (size_t i = 0; i < 16; ++i)
            {
               tail[i] = uniform();
            }
            normal_fill_16(tail);
         }
      }

   private:
      float uniform()
      {
         return static_cast<float>(_engine() & ((1u << 24) - 1)) * (1.0f / 16777216.0f);
      }

      static void normal_fill_16(float* data)
      {
         constexpr double two_pi = 6.283185307179586476925286766559;
         for (int j = 0; j < 8; ++j)
         {
            const float u1 = 1.f - data[j];
            const float u2 = data[j + 8];
            const float radius = std::sqrt(-2.f * std::log(u1));
            const float theta = static_cast<float>(two_pi * u2);
            data[j] = radius * std::cos(theta);
            data[j + 8] = radius * std::sin(theta);
         }
      }

      std::mt19937 _engine;
   };

   // The index where the cumulative energy 'x' (ascending) first falls below 'percentile' of its last value, searching down
   // from the end: AudioSR's _find_cutoff. 0 if it never does.
   inline int64_t find_cutoff(const std::vector<double>& x, double percentile)
   {
      const double threshold = x.back() * percentile;
      for (size_t i = 1; i < x.size(); ++i)
      {
         if (x[x.size() - i] < threshold)
         {
            return static_cast<int64_t>(x.size() - i);
         }
      }
      return 0;
   }
}
