// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "deepfilter.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace ov_deepfilternet
{
   namespace
   {
      // The same arithmetic as torch.lerp, so results stay comparable with the reference implementation.
      inline float lerp(float start, float end, float weight)
      {
         return (weight < 0.5f) ? start + weight * (end - start) : end - (end - start) * (1.f - weight);
      }

      // The same as torch.linspace (float).
      std::vector<float> linspace(double start, double end, int64_t steps)
      {
         std::vector<float> values(static_cast<size_t>(steps));
         if (steps == 1)
         {
            values[0] = static_cast<float>(start);
            return values;
         }
         const float s = static_cast<float>(start);
         const float e = static_cast<float>(end);
         const float step = (e - s) / static_cast<float>(steps - 1);
         const int64_t halfway = steps / 2;
         for (int64_t i = 0; i < steps; ++i)
         {
            values[static_cast<size_t>(i)] = (i < halfway) ? s + step * static_cast<float>(i)
                                                           : e - step * static_cast<float>(steps - i - 1);
         }
         return values;
      }
   }

   DeepFilter::DeepFilter(std::string model_folder, std::string device, ModelSelection model_selection, std::optional<std::string> openvino_cache_dir,
      int64_t sr, int64_t fft_size, int64_t hop_size, int64_t nb_bands, int64_t min_nb_freqs, int64_t nb_df, double alpha)
      : _fft(static_cast<size_t>(fft_size))
   {
      _fft_size = fft_size;
      _frame_size = hop_size;
      _freq_size = fft_size / 2 + 1;
      _wnorm = 1.f / static_cast<float>((fft_size * fft_size) / (2 * _frame_size));

      // Initialize the vorbis window: sin(pi/2*sin^2(pi*n/N))
      _window.resize(static_cast<size_t>(fft_size));
      for (int64_t i = 0; i < fft_size; ++i)
      {
         const float inner = static_cast<float>(std::sin(0.5 * M_PI * (static_cast<double>(i) + 0.5) / static_cast<double>(fft_size / 2)));
         _window[static_cast<size_t>(i)] = static_cast<float>(std::sin(0.5 * M_PI * static_cast<double>(inner * inner)));
      }

      _sr = sr;
      _min_nb_freqs = min_nb_freqs;
      _nb_df = nb_df;

      // The ERB bands: the number of STFT bins of each.
      _erb_widths = {
      2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 5, 7, 7, 8,
      10, 12, 13, 15, 18, 20, 24, 28, 31, 37, 42, 50, 56, 67
      };
      _n_erb_features = nb_bands;
      if (static_cast<int64_t>(_erb_widths.size()) != nb_bands ||
          std::accumulate(_erb_widths.begin(), _erb_widths.end(), int64_t{ 0 }) != _freq_size)
      {
         throw std::invalid_argument("DeepFilter: the ERB bands don't cover the STFT bins");
      }

      _mean_norm_init = { -60., -90. };
      _unit_norm_init = { 0.001, 0.0001 };

      _alpha = static_cast<float>(alpha);

      _dfnet = std::make_shared< DFNetModel >(model_folder, device, model_selection, openvino_cache_dir, _erb_widths, 2, _nb_df);
   }

   std::shared_ptr<std::vector<float>> DeepFilter::filter(const float* noisy_audio, size_t sample_count, std::optional<float> atten_lim_db, float normalize_atten_lim, bool df3_post_filter, ProgressCallbackFunc callback, void* callback_user)
   {

      //TODO: Make this less confusing. The hardcoded 2 here is lookahead.
      // Calculate the 'chunk size' which is the amount of samples that we *always* will pass into forward.
      const int64_t chunk_size = (_dfnet->num_static_hops() - 2) * _frame_size;

      bool pad = true;

      //this might be overkill, but it seems to provide good results... and inference on a 30-second
      // snippet is super fast, so why not.
      //
      //TODO! Even though we overlap 10 seconds, only crossfade half of that (i.e. throw away entirely half of new segment).
      // The start of each new segment has a zero-ed out initial state, and could potentially have weird 'starting' artifacts.
      double crossfade_overlap_seconds = 10;

      int64_t overlap_samples = (int64_t)((double)_sr * (double)crossfade_overlap_seconds);

      // each segment consists of an offset, and size
      std::vector< std::pair<int64_t, int64_t> > segments;

      int64_t total_nsamples = static_cast<int64_t>(sample_count);

      {
         int64_t current_sample = 0;
         while (current_sample < total_nsamples)
         {
            if (current_sample != 0)
            {
               current_sample -= overlap_samples;
            }

            std::pair<int64_t, int64_t> segment = { current_sample,
               std::min(total_nsamples - current_sample, chunk_size) };

            segments.push_back(segment);

            current_sample += chunk_size;
         }
      }

      std::shared_ptr< std::vector<float> > output_wav = std::make_shared < std::vector<float> >(sample_count);

      for (size_t segmenti = 0; segmenti < segments.size(); segmenti++)
      {
         auto src_offset = segments[segmenti].first;
         auto src_size = segments[segmenti].second;

         // always chunk_size samples: the last segment is padded with zeros
         std::vector<float> chunk(static_cast<size_t>(chunk_size), 0.f);
         std::copy(noisy_audio + src_offset, noisy_audio + src_offset + src_size, chunk.begin());

         auto wav = forward(chunk, pad, atten_lim_db, normalize_atten_lim, df3_post_filter);

         if (segmenti == 0)
         {
            std::copy(wav->begin(), wav->begin() + src_size, output_wav->begin());
         }
         else
         {
            //cross-fade
            float* pLast = output_wav->data() + src_offset;
            const float* pNew = wav->data();

            const int64_t valid_overlap_samples = std::min(overlap_samples, src_size);
            const auto multiplier = linspace(0.0, 1.0, valid_overlap_samples);
            for (int64_t i = 0; i < valid_overlap_samples; ++i)
            {
               const float m = multiplier[static_cast<size_t>(i)];
               pLast[i] = pNew[i] * m + pLast[i] * (1.f - m);
            }

            std::copy(pNew + valid_overlap_samples, pNew + src_size, pLast + valid_overlap_samples);
         }

         if (callback)
         {
            float perc_complete = (float)(segmenti + 1) / segments.size();
            if (!callback(perc_complete, callback_user))
            {
               //callback returned false, so return empty wav
               return {};
            }
         }
      }

      return output_wav;
   }

   std::shared_ptr<std::vector<float>> DeepFilter::forward(const std::vector<float>& noisy_audio, bool pad, std::optional<float> atten_lim_db, float normalize_atten_lim, bool df3_post_filter)
   {
      const size_t orig_len = noisy_audio.size();

      std::vector<float> audio = noisy_audio;
      if (pad)
      {
         // Pad audio to compensate for the delay due to the real-time STFT implementation
         audio.resize(orig_len + static_cast<size_t>(_fft_size), 0.f);
      }
      if (audio.size() % static_cast<size_t>(_frame_size) != 0 ||
          static_cast<int64_t>(audio.size()) / _frame_size != _dfnet->num_static_hops())
      {
         throw std::invalid_argument("DeepFilter: unexpected length of the audio chunk");
      }

      std::vector<Complex> spec, spec_feat;
      std::vector<float> erb_feat;
      _df_features(audio, spec, erb_feat, spec_feat);

      auto enhanced = _dfnet->forward(spec, erb_feat, spec_feat, df3_post_filter);

      if (atten_lim_db && (std::abs(*atten_lim_db) > 0))
      {
         // limit the attenuation: blend the noisy spectrum back in
         const float lim = std::pow(10.f, (-std::abs(*atten_lim_db) / normalize_atten_lim));
         for (size_t i = 0; i < enhanced.size(); ++i)
         {
            enhanced[i] = { lerp(enhanced[i].real(), spec[i].real(), lim), lerp(enhanced[i].imag(), spec[i].imag(), lim) };
         }
      }

      const auto synthesized = _synthesis_time(enhanced);

      auto wav = std::make_shared< std::vector<float> >(orig_len);
      if (pad)
      {
         const size_t d = static_cast<size_t>(_fft_size - _frame_size);
         std::copy(synthesized.begin() + d, synthesized.begin() + d + orig_len, wav->begin());
      }
      else
      {
         std::copy(synthesized.begin(), synthesized.begin() + orig_len, wav->begin());
      }
      return wav;
   }

   void DeepFilter::_df_features(const std::vector<float>& audio, std::vector<Complex>& spec, std::vector<float>& erb_feat, std::vector<Complex>& spec_feat)
   {
      const size_t frame = static_cast<size_t>(_frame_size);
      const size_t fft = static_cast<size_t>(_fft_size);
      const size_t F = static_cast<size_t>(_freq_size);
      const size_t B = static_cast<size_t>(_n_erb_features);
      const size_t D = static_cast<size_t>(_nb_df);
      const size_t T = audio.size() / frame;

      spec.assign(T * F, Complex{});
      erb_feat.assign(T * B, 0.f);
      spec_feat.assign(T * D, Complex{});

      // the states that run through the frames
      std::vector<float> analysis_mem(fft - frame, 0.f);
      auto erb_norm_state = linspace(_mean_norm_init[0], _mean_norm_init[1], _n_erb_features);
      auto unit_norm_state = linspace(_unit_norm_init[0], _unit_norm_init[1], _nb_df);

      std::vector<float> buf(fft);
      std::vector<float> erb(B);
      for (size_t t = 0; t < T; ++t)
      {
         const float* input_frame = audio.data() + t * frame;

         // STFT frame: the second part of the window is on the new input frame,
         // the first part on the previous one.
         for (size_t i = 0; i < fft - frame; ++i)
         {
            buf[i] = analysis_mem[i] * _window[i];
         }
         for (size_t i = 0; i < frame; ++i)
         {
            buf[fft - frame + i] = input_frame[i] * _window[fft - frame + i];
         }
         Complex* bins = spec.data() + t * F;
         _fft.forward(buf.data(), bins);
         for (size_t f = 0; f < F; ++f)
         {
            bins[f] = { bins[f].real() * _wnorm, bins[f].imag() * _wnorm };
         }
         std::copy(input_frame, input_frame + frame, analysis_mem.begin());

         // ERB features: mean power per band in dB, normalized with a running mean.
         size_t first = 0;
         for (size_t b = 0; b < B; ++b)
         {
            const size_t width = static_cast<size_t>(_erb_widths[b]);
            const float weight = 1.0f / static_cast<float>(width);
            float sum = 0.f;
            for (size_t f = first; f < first + width; ++f)
            {
               const float power = bins[f].real() * bins[f].real() + bins[f].imag() * bins[f].imag();
               sum += weight * power;
            }
            first += width;
            erb[b] = 10.0f * std::log10(sum + 1e-10f);

            erb_norm_state[b] = lerp(erb[b], erb_norm_state[b], _alpha);
            erb_feat[t * B + b] = (erb[b] - erb_norm_state[b]) / 40.0f;
         }

         // The complex features of the lowest bins, normalized by a running magnitude.
         for (size_t f = 0; f < D; ++f)
         {
            unit_norm_state[f] = lerp(std::abs(bins[f]), unit_norm_state[f], _alpha);
            const float scale = std::sqrt(unit_norm_state[f]);
            spec_feat[t * D + f] = { bins[f].real() / scale, bins[f].imag() / scale };
         }
      }
   }

   std::vector<float> DeepFilter::_synthesis_time(const std::vector<Complex>& spec)
   {
      const size_t frame = static_cast<size_t>(_frame_size);
      const size_t fft = static_cast<size_t>(_fft_size);
      const size_t F = static_cast<size_t>(_freq_size);
      const size_t T = spec.size() / F;

      std::vector<float> output(T * frame);
      std::vector<float> synthesis_mem(fft - frame, 0.f);
      std::vector<float> x(fft);
      for (size_t t = 0; t < T; ++t)
      {
         _fft.inverse(spec.data() + t * F, x.data());
         for (size_t i = 0; i < fft; ++i)
         {
            x[i] *= _window[i];
         }

         // overlap-add: the first part of the frame goes on top of the previous frame's tail.
         for (size_t i = 0; i < frame; ++i)
         {
            output[t * frame + i] = x[i] + synthesis_mem[i];
         }
         std::copy(x.begin() + frame, x.end(), synthesis_mem.begin());
      }
      return output;
   }
}
