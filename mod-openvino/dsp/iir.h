// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

// The scipy.signal pieces AudioSR's lowpass filter (audiosr/lowpass.py) is made of, in double precision:
//   butter(order, wn, 'low', output='sos'), sosfiltfilt (odd padding, steady-state initial conditions) and
//   resample_poly (Kaiser windowed FIR, beta 5, zero padding), plus align_length.
// They follow scipy 1.x's algorithms, so that the results agree with it to rounding.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ov_dsp
{
   // One second-order section: y = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2) x
   struct Sos
   {
      double b0, b1, b2, a1, a2;
   };

   // scipy.signal.butter(order, wn, btype='low', output='sos', fs=None): wn is relative to the Nyquist frequency (0 < wn < 1).
   // The sections of an even order are ordered like scipy's (the pair of poles furthest from the unit circle first, the
   // gain in the first section), so the numbers agree to rounding; an odd order gives the same filter in another order.
   inline std::vector<Sos> butter_lowpass(int order, double wn)
   {
      if (order < 1 || !(wn > 0.0 && wn < 1.0))
      {
         throw std::invalid_argument("butter_lowpass: need order >= 1 and 0 < wn < 1");
      }
      const double pi = 3.14159265358979323846;
      const double fs2 = 4.0; // 2 * fs, with fs = 2 as in scipy's digital design
      const double warped = fs2 * std::tan(pi * wn / 2.0);

      // analog Butterworth prototype poles, scaled to the cutoff, then the bilinear transform
      std::vector<std::complex<double>> poles;
      std::complex<double> denominator = 1.0;
      for (int k = 1; k <= order; ++k)
      {
         const double angle = pi * static_cast<double>(2 * k + order - 1) / static_cast<double>(2 * order);
         const std::complex<double> p = std::complex<double>(std::cos(angle), std::sin(angle)) * warped;
         poles.push_back((fs2 + p) / (fs2 - p));
         denominator *= (fs2 - p);
      }
      // bilinear_zpk: k_digital = k_analog * real(prod(fs2 - zeros) / prod(fs2 - poles)), k_analog = warped^order, no analog zeros
      const double gain = std::pow(warped, order) * (1.0 / denominator).real();

      // pair complex conjugates (those with a positive imaginary part), plus a real pole for an odd order
      std::vector<std::complex<double>> upper, real_poles;
      for (const auto& p : poles)
      {
         if (std::abs(p.imag()) < 1e-12)
         {
            real_poles.push_back(p);
         }
         else if (p.imag() > 0)
         {
            upper.push_back(p);
         }
      }
      // furthest from the unit circle first
      std::sort(upper.begin(), upper.end(), [](const auto& l, const auto& r) { return std::abs(l) < std::abs(r); });
      std::vector<Sos> sos;
      for (const auto& p : upper)
      {
         sos.push_back({ 1.0, 2.0, 1.0, -2.0 * p.real(), std::norm(p) });
      }
      if (!real_poles.empty())
      {
         sos.push_back({ 1.0, 1.0, 0.0, -real_poles[0].real(), 0.0 });
      }
      sos[0].b0 *= gain;
      sos[0].b1 *= gain;
      sos[0].b2 *= gain;
      return sos;
   }

   // scipy.signal.sosfilt (direct form II transposed), in place; zi: two values per section (modified).
   inline void sosfilt(const std::vector<Sos>& sos, std::vector<double>& x, std::vector<double>& zi)
   {
      for (size_t s = 0; s < sos.size(); ++s)
      {
         const Sos& c = sos[s];
         double z0 = zi[2 * s], z1 = zi[2 * s + 1];
         for (double& v : x)
         {
            const double in = v;
            const double out = c.b0 * in + z0;
            z0 = c.b1 * in - c.a1 * out + z1;
            z1 = c.b2 * in - c.a2 * out;
            v = out;
         }
         zi[2 * s] = z0;
         zi[2 * s + 1] = z1;
      }
   }

   // scipy.signal.sosfilt_zi: the initial state for a unit step input.
   inline std::vector<double> sosfilt_zi(const std::vector<Sos>& sos)
   {
      std::vector<double> zi(2 * sos.size());
      double scale = 1.0;
      for (size_t s = 0; s < sos.size(); ++s)
      {
         const Sos& c = sos[s];
         // lfilter_zi: (I - A^T) zi = B, with A the companion matrix of a: [[1 + a1, -1], [a2, 1]] zi = [b1 - a1 b0, b2 - a2 b0]
         const double m00 = 1.0 + c.a1, m01 = -1.0, m10 = c.a2, m11 = 1.0;
         const double r0 = c.b1 - c.a1 * c.b0, r1 = c.b2 - c.a2 * c.b0;
         const double det = m00 * m11 - m01 * m10;
         zi[2 * s] = scale * ((r0 * m11 - m01 * r1) / det);
         zi[2 * s + 1] = scale * ((m00 * r1 - m10 * r0) / det);
         scale *= (c.b0 + c.b1 + c.b2) / (1.0 + c.a1 + c.a2);
      }
      return zi;
   }

   // scipy.signal.sosfiltfilt(sos, x) with the default padtype 'odd' and padlen.
   inline std::vector<double> sosfiltfilt(const std::vector<Sos>& sos, const std::vector<double>& x)
   {
      size_t ntaps = 2 * sos.size() + 1;
      size_t zero_b2 = 0, zero_a2 = 0;
      for (const auto& c : sos)
      {
         zero_b2 += (c.b2 == 0.0);
         zero_a2 += (c.a2 == 0.0);
      }
      ntaps -= std::min(zero_b2, zero_a2);
      const size_t edge = ntaps * 3;
      if (x.size() <= edge)
      {
         throw std::invalid_argument("sosfiltfilt: the signal is too short");
      }

      // odd extension
      std::vector<double> ext(x.size() + 2 * edge);
      for (size_t i = 0; i < edge; ++i)
      {
         ext[i] = 2.0 * x[0] - x[edge - i];
         ext[edge + x.size() + i] = 2.0 * x.back() - x[x.size() - 2 - i];
      }
      std::copy(x.begin(), x.end(), ext.begin() + edge);

      const auto zi0 = sosfilt_zi(sos);
      std::vector<double> zi(zi0.size());
      for (size_t i = 0; i < zi.size(); ++i)
      {
         zi[i] = zi0[i] * ext.front();
      }
      sosfilt(sos, ext, zi);
      const double last = ext.back();
      std::reverse(ext.begin(), ext.end());
      for (size_t i = 0; i < zi.size(); ++i)
      {
         zi[i] = zi0[i] * last;
      }
      sosfilt(sos, ext, zi);
      std::reverse(ext.begin(), ext.end());
      return std::vector<double>(ext.begin() + edge, ext.end() - edge);
   }

   // scipy.signal.resample_poly(x, up, down) with the default window ('kaiser', 5.0) and zero padding.
   inline std::vector<double> resample_poly(const std::vector<double>& x, int64_t up, int64_t down)
   {
      if (up < 1 || down < 1)
      {
         throw std::invalid_argument("resample_poly: up and down must be positive");
      }
      const int64_t g = std::gcd(up, down);
      up /= g;
      down /= g;
      if (up == 1 && down == 1)
      {
         return x;
      }
      const int64_t n_in = static_cast<int64_t>(x.size());
      int64_t n_out = n_in * up;
      n_out = n_out / down + ((n_out % down) ? 1 : 0);

      const int64_t max_rate = std::max(up, down);
      const double f_c = 1.0 / static_cast<double>(max_rate);
      const int64_t half_len = 10 * max_rate;
      const int64_t n_taps = 2 * half_len + 1;

      // firwin(n_taps, f_c, window=('kaiser', 5.0)), scaled to a DC gain of 1, then times 'up'
      const double pi = 3.14159265358979323846;
      const double beta = 5.0;
      auto bessel_i0 = [](double v) {
         double sum = 1.0, term = 1.0;
         const double q = v * v / 4.0;
         for (int k = 1; k < 500; ++k)
         {
            term *= q / (static_cast<double>(k) * static_cast<double>(k));
            sum += term;
            if (term < sum * 1e-18)
            {
               break;
            }
         }
         return sum;
      };
      std::vector<double> h(static_cast<size_t>(n_taps));
      const double alpha = 0.5 * static_cast<double>(n_taps - 1);
      const double i0_beta = bessel_i0(beta);
      double total = 0.0;
      for (int64_t i = 0; i < n_taps; ++i)
      {
         const double m = static_cast<double>(i) - alpha;
         const double arg = pi * f_c * m;
         const double sinc = (m == 0.0) ? 1.0 : std::sin(arg) / arg;
         const double r = m / alpha;
         const double window = bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / i0_beta;
         h[static_cast<size_t>(i)] = f_c * sinc * window;
         total += h[static_cast<size_t>(i)];
      }
      for (auto& v : h)
      {
         v = v / total * static_cast<double>(up);
      }

      // padding and the index of the first output sample, as scipy
      const int64_t n_pre_pad = down - half_len % down;
      int64_t n_post_pad = 0;
      const int64_t n_pre_remove = (half_len + n_pre_pad) / down;
      auto output_len = [&](int64_t len_h) { return ((n_in - 1) * up + len_h - 1) / down + 1; };
      while (output_len(n_taps + n_pre_pad + n_post_pad) < n_out + n_pre_remove)
      {
         ++n_post_pad;
      }
      std::vector<double> padded(static_cast<size_t>(n_pre_pad), 0.0);
      padded.insert(padded.end(), h.begin(), h.end());
      padded.resize(padded.size() + static_cast<size_t>(n_post_pad), 0.0);
      const int64_t len_h = static_cast<int64_t>(padded.size());

      // upfirdn(h, x, up, down): y[m] = sum_k x[k] * h[m * down - k * up]
      std::vector<double> y(static_cast<size_t>(n_out));
      for (int64_t m = 0; m < n_out; ++m)
      {
         const int64_t center = (m + n_pre_remove) * down; // index into the full convolution
         // k with 0 <= center - k * up < len_h
         int64_t k_first = (center - (len_h - 1) + up - 1) / up;
         if (center - (len_h - 1) < 0)
         {
            k_first = 0;
         }
         const int64_t k_last = std::min<int64_t>(n_in - 1, center / up);
         double sum = 0.0;
         for (int64_t k = k_first; k <= k_last; ++k)
         {
            sum += x[static_cast<size_t>(k)] * padded[static_cast<size_t>(center - k * up)];
         }
         y[static_cast<size_t>(m)] = sum;
      }
      return y;
   }

   // AudioSR's align_length: y cut or zero-padded to length n.
   inline std::vector<double> align_length(std::vector<double> y, size_t n)
   {
      y.resize(n, 0.0);
      return y;
   }

   // audiosr.lowpass.lowpass(data, highcut, fs, order=8, _type="butter"): sosfiltfilt, a resample round trip to a sample rate
   // of 2 * highcut and back, and sosfiltfilt again. A cutoff at or above the Nyquist frequency leaves the signal as it is
   // (scipy's butter would raise an error).
   inline std::vector<double> audiosr_lowpass(const std::vector<double>& data, int64_t highcut, double fs, int order = 8)
   {
      const double nyquist = 0.5 * fs;
      const double hi = static_cast<double>(highcut) / nyquist;
      if (!(hi > 0.0 && hi < 1.0))
      {
         return data;
      }
      const auto sos = butter_lowpass(order, hi);
      auto y = align_length(sosfiltfilt(sos, data), data.size());
      const size_t y_length = y.size();

      // stft_hard_lowpass: down to int(hi * fs) and up again
      const int64_t fs_ori = static_cast<int64_t>(fs);
      const int64_t fs_down = static_cast<int64_t>(hi * static_cast<double>(fs_ori));
      if (fs_down < 1)
      {
         return y;
      }
      y = resample_poly(y, fs_down, fs_ori);
      y = resample_poly(y, fs_ori, fs_down);
      y = align_length(std::move(y), data.size());

      y = sosfiltfilt(sos, y);
      return align_length(std::move(y), y_length);
   }
}
