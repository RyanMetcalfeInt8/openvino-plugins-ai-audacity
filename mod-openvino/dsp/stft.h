// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <thread>
#include <vector>

#include "fft.h"

namespace ov_dsp
{
   // The Hann window of torch.hann_window (periodic by default).
   inline std::vector<float> hann_window(size_t n, bool periodic = true)
   {
      std::vector<float> w(n);
      const double denominator = static_cast<double>(periodic ? n : n - 1);
      for (size_t i = 0; i < n; ++i)
      {
         w[i] = (n == 1) ? 1.f : static_cast<float>(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * static_cast<double>(i) / denominator));
      }
      return w;
   }

   // A thread count for a transform that runs while nothing else does (a demix chunk's transforms: the model's
   // inference is not running at that time).
   inline unsigned default_threads()
   {
      return std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
   }

   // torch.stft / torch.istft with center=True, pad_mode="reflect", onesided=True, for real signals, on a batch of rows
   // (the channels, or the stems and channels, of a model). Spectrogram layout per row: spec[bin * frames + frame]
   // (torch's [freq, time]). With threads > 1 the work of a call is split over rows and frame ranges.
   // An instance keeps scratch buffers: one call at a time.
   class Stft
   {
   public:
      // window.size() == n_fft (a shorter window would have to be centered in the frame; not needed so far).
      // center=false: forward() takes the frames that fit in the signal as it is (torch.stft(center=False); the caller
      // pads). zero_pad: the padding of center=True is zeros (librosa.stft, pad_mode='constant'), not reflection.
      // inverse() is for center=True.
      Stft(size_t n_fft, size_t hop, std::vector<float> window, bool normalized, unsigned threads = 1, bool center = true,
         bool zero_pad = false)
         : _n_fft(n_fft), _hop(hop), _window(std::move(window)), _normalized(normalized), _threads(std::max(1u, threads)),
           _center(center), _zero_pad(zero_pad)
      {
         if (_window.size() != n_fft || hop == 0 || n_fft < 2)
         {
            throw std::invalid_argument("Stft: bad window or hop");
         }
         for (unsigned i = 0; i < _threads; ++i)
         {
            _ffts.emplace_back(n_fft);
         }
      }

      size_t bins() const { return _n_fft / 2 + 1; }
      size_t frames_for(size_t length) const
      {
         return _center ? 1 + length / _hop : (length < _n_fft ? 0 : 1 + (length - _n_fft) / _hop);
      }

      // x: rows of 'length' samples, row r starting at x + r * in_stride.
      // spec: row r starting at spec + r * spec_stride, bins() * frames_for(length) values each.
      void forward(const float* x, size_t rows, size_t length, size_t in_stride, std::complex<float>* spec, size_t spec_stride)
      {
         if (_center && !_zero_pad && length <= _n_fft / 2)
         {
            throw std::invalid_argument("Stft: signal too short for reflect padding");
         }
         const size_t frames = frames_for(length);
         const size_t half = _center ? _n_fft / 2 : 0;
         const float scale = _normalized ? 1.f / std::sqrt(static_cast<float>(_n_fft)) : 1.f;
         const long long len = static_cast<long long>(length);
         const size_t nbins = bins();

         const auto tasks = split(rows, frames);
         run(tasks.size(), [&](unsigned worker, size_t index) {
            const Task& task = tasks[index];
            RealFft& fft = _ffts[worker];
            std::vector<float> frame(_n_fft);
            std::vector<std::complex<float>> out(nbins);
            const float* signal = x + task.row * in_stride;
            std::complex<float>* dst = spec + task.row * spec_stride;
            for (size_t t = task.first; t < task.last; ++t)
            {
               // frame t covers samples t*hop - half .. t*hop - half + n_fft of the signal, reflected at both ends
               const long long start = static_cast<long long>(t * _hop) - static_cast<long long>(half);
               for (size_t i = 0; i < _n_fft; ++i)
               {
                  long long j = start + static_cast<long long>(i);
                  if (_zero_pad && (j < 0 || j >= len))
                  {
                     frame[i] = 0.f;
                     continue;
                  }
                  if (j < 0)
                  {
                     j = -j;
                  }
                  if (j >= len)
                  {
                     j = 2 * (len - 1) - j;
                  }
                  frame[i] = signal[j] * _window[i];
               }
               fft.forward(frame.data(), out.data());
               for (size_t k = 0; k < nbins; ++k)
               {
                  dst[k * frames + t] = { out[k].real() * scale, out[k].imag() * scale };
               }
            }
         });
      }

      // spec: rows of bins() * frames values (row r at spec + r * spec_stride).
      // y: rows of 'length' samples, row r at y + r * y_stride (length 0: the natural length, (frames - 1) * hop).
      void inverse(const std::complex<float>* spec, size_t rows, size_t frames, size_t spec_stride, size_t length, float* y, size_t y_stride)
      {
         if (frames == 0)
         {
            throw std::invalid_argument("Stft: no frames");
         }
         const size_t half = _n_fft / 2;
         const size_t full = (frames - 1) * _hop + _n_fft;
         const size_t out_length = length ? length : full - 2 * half;
         const float scale = _normalized ? 1.f / std::sqrt(static_cast<float>(_n_fft)) : 1.f / static_cast<float>(_n_fft);
         const size_t nbins = bins();
         prepareEnvelope(frames);

         // Each task overlap-adds the frames of one row's range into a buffer of its own, which covers just those frames.
         const auto tasks = split(rows, frames);
         std::vector<std::vector<float>> parts(tasks.size());
         run(tasks.size(), [&](unsigned worker, size_t index) {
            const Task& task = tasks[index];
            RealFft& fft = _ffts[worker];
            std::vector<std::complex<float>> in(nbins);
            std::vector<float> frame(_n_fft);
            auto& part = parts[index];
            part.assign((task.last - task.first - 1) * _hop + _n_fft, 0.f);
            const std::complex<float>* src = spec + task.row * spec_stride;
            for (size_t t = task.first; t < task.last; ++t)
            {
               for (size_t k = 0; k < nbins; ++k)
               {
                  in[k] = src[k * frames + t];
               }
               fft.inverse(in.data(), frame.data());
               float* dst = part.data() + (t - task.first) * _hop;
               for (size_t i = 0; i < _n_fft; ++i)
               {
                  dst[i] += frame[i] * scale * _window[i];
               }
            }
         });

         // add the parts of each row up, cut the trimmed ends, divide by the window envelope
         std::vector<float> total(full);
         size_t index = 0;
         for (size_t r = 0; r < rows; ++r)
         {
            std::fill(total.begin(), total.end(), 0.f);
            for (; index < tasks.size() && tasks[index].row == r; ++index)
            {
               const float* part = parts[index].data();
               float* dst = total.data() + tasks[index].first * _hop;
               for (size_t i = 0, n = parts[index].size(); i < n; ++i)
               {
                  dst[i] += part[i];
               }
            }
            float* out = y + r * y_stride;
            for (size_t i = 0; i < out_length; ++i)
            {
               const size_t j = half + i;
               out[i] = (j < full) ? total[j] * _inverse_envelope[j] : 0.f;
            }
         }
      }

   private:
      struct Task
      {
         size_t row, first, last; // frames [first, last) of the row
      };

      // rows x frame ranges: enough tasks to keep the threads busy, not many more.
      std::vector<Task> split(size_t rows, size_t frames) const
      {
         size_t chunks = 1;
         if (_threads > 1)
         {
            chunks = std::min<size_t>(std::max<size_t>(1, (4 * _threads + rows - 1) / rows), std::max<size_t>(1, frames / 8));
         }
         std::vector<Task> tasks;
         for (size_t r = 0; r < rows; ++r)
         {
            for (size_t c = 0; c < chunks; ++c)
            {
               const size_t first = frames * c / chunks, last = frames * (c + 1) / chunks;
               if (last > first)
               {
                  tasks.push_back({ r, first, last });
               }
            }
         }
         return tasks;
      }

      template <typename F>
      void run(size_t count, F&& body)
      {
         const unsigned workers = static_cast<unsigned>(std::min<size_t>(_threads, count));
         if (workers <= 1)
         {
            for (size_t i = 0; i < count; ++i)
            {
               body(0u, i);
            }
            return;
         }
         std::atomic<size_t> next{ 0 };
         auto work = [&](unsigned worker) {
            for (size_t i = next++; i < count; i = next++)
            {
               body(worker, i);
            }
         };
         std::vector<std::thread> pool;
         for (unsigned w = 1; w < workers; ++w)
         {
            pool.emplace_back(work, w);
         }
         work(0);
         for (auto& t : pool)
         {
            t.join();
         }
      }

      // 1 / (the squared window, overlap-added over all frames), as torch.istft divides by it
      void prepareEnvelope(size_t frames)
      {
         if (_envelope_frames == frames)
         {
            return;
         }
         const size_t full = (frames - 1) * _hop + _n_fft;
         std::vector<float> envelope(full, 0.f);
         for (size_t t = 0; t < frames; ++t)
         {
            float* dst = envelope.data() + t * _hop;
            for (size_t i = 0; i < _n_fft; ++i)
            {
               dst[i] += _window[i] * _window[i];
            }
         }
         _inverse_envelope.resize(full);
         for (size_t i = 0; i < full; ++i)
         {
            _inverse_envelope[i] = envelope[i] > 1e-11f ? 1.f / envelope[i] : 0.f;
         }
         _envelope_frames = frames;
      }

      size_t _n_fft;
      size_t _hop;
      std::vector<float> _window;
      bool _normalized;
      unsigned _threads;
      bool _center;
      bool _zero_pad;
      std::vector<RealFft> _ffts;
      size_t _envelope_frames = 0;
      std::vector<float> _inverse_envelope;
   };
}
