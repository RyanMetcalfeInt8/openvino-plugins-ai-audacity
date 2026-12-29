// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ov_dsp
{
   // Complex FFT of any length n: Stockham autosort, mixed radix (4, 2, 3 specialized; other primes generic, O(p^2) per
   // butterfly), on separate real and imaginary arrays. Fast for lengths made of small primes.
   // forward() is unscaled and in place: X[k] = sum_j x[j] e^{-2 pi i jk/n}. An instance keeps scratch buffers.
   class ComplexFft
   {
   public:
      explicit ComplexFft(size_t n) : _n(n), _re(n), _im(n)
      {
         if (n == 0)
         {
            throw std::invalid_argument("ComplexFft: size must be positive");
         }
         std::vector<size_t> radices;
         size_t rest = n;
         while (rest % 4 == 0)
         {
            radices.push_back(4);
            rest /= 4;
         }
         if (rest % 2 == 0)
         {
            radices.push_back(2);
            rest /= 2;
         }
         for (size_t p = 3; p * p <= rest; p += 2)
         {
            while (rest % p == 0)
            {
               radices.push_back(p);
               rest /= p;
            }
         }
         if (rest > 1)
         {
            radices.push_back(rest);
         }

         const double tau = 6.28318530717958647692;
         size_t length = n, stride = 1;
         for (size_t radix : radices)
         {
            Stage stage;
            stage.radix = radix;
            stage.stride = stride;
            stage.groups = length / radix;
            stage.twiddle.resize(stage.groups * (radix - 1) * 2);
            for (size_t p = 0; p < stage.groups; ++p)
            {
               for (size_t k = 1; k < radix; ++k)
               {
                  const double angle = -tau * static_cast<double>(p * k) / static_cast<double>(length);
                  stage.twiddle[(p * (radix - 1) + (k - 1)) * 2] = static_cast<float>(std::cos(angle));
                  stage.twiddle[(p * (radix - 1) + (k - 1)) * 2 + 1] = static_cast<float>(std::sin(angle));
               }
            }
            if (radix != 2 && radix != 3 && radix != 4)
            {
               stage.root.resize(radix * 2);
               for (size_t k = 0; k < radix; ++k)
               {
                  const double angle = -tau * static_cast<double>(k) / static_cast<double>(radix);
                  stage.root[k * 2] = static_cast<float>(std::cos(angle));
                  stage.root[k * 2 + 1] = static_cast<float>(std::sin(angle));
               }
            }
            _stages.push_back(std::move(stage));
            length /= radix;
            stride *= radix;
         }
      }

      size_t size() const { return _n; }

      void forward(float* re, float* im)
      {
         float* xr = re;
         float* xi = im;
         float* yr = _re.data();
         float* yi = _im.data();
         for (const Stage& stage : _stages)
         {
            switch (stage.radix)
            {
            case 2: radix2(stage, xr, xi, yr, yi); break;
            case 3: radix3(stage, xr, xi, yr, yi); break;
            case 4: radix4(stage, xr, xi, yr, yi); break;
            default: generic(stage, xr, xi, yr, yi); break;
            }
            std::swap(xr, yr);
            std::swap(xi, yi);
         }
         if (xr != re)
         {
            std::copy(xr, xr + _n, re);
            std::copy(xi, xi + _n, im);
         }
      }

   private:
      struct Stage
      {
         size_t radix = 0;
         size_t stride = 1;  // product of the radices before this stage
         size_t groups = 0;  // length / radix of the sub-transforms of this stage
         std::vector<float> twiddle; // for each group p and k = 1..radix-1: e^{-2 pi i p k / length}
         std::vector<float> root;    // generic stages: e^{-2 pi i k / radix}
      };

      static void radix2(const Stage& st, const float* xr, const float* xi, float* yr, float* yi)
      {
         const size_t s = st.stride, m = st.groups;
         for (size_t p = 0; p < m; ++p)
         {
            const float wr = st.twiddle[p * 2], wi = st.twiddle[p * 2 + 1];
            const float* a_r = xr + s * p;
            const float* a_i = xi + s * p;
            const float* b_r = xr + s * (p + m);
            const float* b_i = xi + s * (p + m);
            float* y0r = yr + s * (2 * p);
            float* y0i = yi + s * (2 * p);
            float* y1r = yr + s * (2 * p + 1);
            float* y1i = yi + s * (2 * p + 1);
            for (size_t q = 0; q < s; ++q)
            {
               const float dr = a_r[q] - b_r[q], di = a_i[q] - b_i[q];
               y0r[q] = a_r[q] + b_r[q];
               y0i[q] = a_i[q] + b_i[q];
               y1r[q] = dr * wr - di * wi;
               y1i[q] = dr * wi + di * wr;
            }
         }
      }

      static void radix3(const Stage& st, const float* xr, const float* xi, float* yr, float* yi)
      {
         const size_t s = st.stride, m = st.groups;
         const float k = 0.86602540378443864676f; // sin(pi/3)
         for (size_t p = 0; p < m; ++p)
         {
            const float w1r = st.twiddle[(p * 2) * 2], w1i = st.twiddle[(p * 2) * 2 + 1];
            const float w2r = st.twiddle[(p * 2 + 1) * 2], w2i = st.twiddle[(p * 2 + 1) * 2 + 1];
            const float *a0r = xr + s * p, *a0i = xi + s * p;
            const float *a1r = xr + s * (p + m), *a1i = xi + s * (p + m);
            const float *a2r = xr + s * (p + 2 * m), *a2i = xi + s * (p + 2 * m);
            float *y0r = yr + s * (3 * p), *y0i = yi + s * (3 * p);
            float *y1r = yr + s * (3 * p + 1), *y1i = yi + s * (3 * p + 1);
            float *y2r = yr + s * (3 * p + 2), *y2i = yi + s * (3 * p + 2);
            for (size_t q = 0; q < s; ++q)
            {
               const float t1r = a1r[q] + a2r[q], t1i = a1i[q] + a2i[q];
               const float t2r = a0r[q] - 0.5f * t1r, t2i = a0i[q] - 0.5f * t1i;
               const float dr = a1r[q] - a2r[q], di = a1i[q] - a2i[q];
               // -i * k * d = (k * di, -k * dr)
               const float u1r = t2r + k * di, u1i = t2i - k * dr;
               const float u2r = t2r - k * di, u2i = t2i + k * dr;
               y0r[q] = a0r[q] + t1r;
               y0i[q] = a0i[q] + t1i;
               y1r[q] = u1r * w1r - u1i * w1i;
               y1i[q] = u1r * w1i + u1i * w1r;
               y2r[q] = u2r * w2r - u2i * w2i;
               y2i[q] = u2r * w2i + u2i * w2r;
            }
         }
      }

      static void radix4(const Stage& st, const float* xr, const float* xi, float* yr, float* yi)
      {
         const size_t s = st.stride, m = st.groups;
         for (size_t p = 0; p < m; ++p)
         {
            const float* tw = &st.twiddle[p * 3 * 2];
            const float w1r = tw[0], w1i = tw[1], w2r = tw[2], w2i = tw[3], w3r = tw[4], w3i = tw[5];
            const float *a0r = xr + s * p, *a0i = xi + s * p;
            const float *a1r = xr + s * (p + m), *a1i = xi + s * (p + m);
            const float *a2r = xr + s * (p + 2 * m), *a2i = xi + s * (p + 2 * m);
            const float *a3r = xr + s * (p + 3 * m), *a3i = xi + s * (p + 3 * m);
            float *y0r = yr + s * (4 * p), *y0i = yi + s * (4 * p);
            float *y1r = yr + s * (4 * p + 1), *y1i = yi + s * (4 * p + 1);
            float *y2r = yr + s * (4 * p + 2), *y2i = yi + s * (4 * p + 2);
            float *y3r = yr + s * (4 * p + 3), *y3i = yi + s * (4 * p + 3);
            for (size_t q = 0; q < s; ++q)
            {
               const float c0r = a0r[q] + a2r[q], c0i = a0i[q] + a2i[q];
               const float c1r = a0r[q] - a2r[q], c1i = a0i[q] - a2i[q];
               const float c2r = a1r[q] + a3r[q], c2i = a1i[q] + a3i[q];
               const float er = a1r[q] - a3r[q], ei = a1i[q] - a3i[q];
               const float c3r = ei, c3i = -er; // -i * (a1 - a3)
               y0r[q] = c0r + c2r;
               y0i[q] = c0i + c2i;
               const float u1r = c1r + c3r, u1i = c1i + c3i;
               const float u2r = c0r - c2r, u2i = c0i - c2i;
               const float u3r = c1r - c3r, u3i = c1i - c3i;
               y1r[q] = u1r * w1r - u1i * w1i;
               y1i[q] = u1r * w1i + u1i * w1r;
               y2r[q] = u2r * w2r - u2i * w2i;
               y2i[q] = u2r * w2i + u2i * w2r;
               y3r[q] = u3r * w3r - u3i * w3i;
               y3i[q] = u3r * w3i + u3i * w3r;
            }
         }
      }

      static void generic(const Stage& st, const float* xr, const float* xi, float* yr, float* yi)
      {
         const size_t s = st.stride, m = st.groups, r = st.radix;
         std::vector<float> ar(r), ai(r);
         for (size_t p = 0; p < m; ++p)
         {
            for (size_t q = 0; q < s; ++q)
            {
               for (size_t j = 0; j < r; ++j)
               {
                  ar[j] = xr[q + s * (p + j * m)];
                  ai[j] = xi[q + s * (p + j * m)];
               }
               for (size_t i = 0; i < r; ++i)
               {
                  float sr = 0.f, si = 0.f;
                  for (size_t j = 0; j < r; ++j)
                  {
                     const size_t e = (i * j) % r;
                     const float cr = st.root[e * 2], ci = st.root[e * 2 + 1];
                     sr += ar[j] * cr - ai[j] * ci;
                     si += ar[j] * ci + ai[j] * cr;
                  }
                  if (i > 0)
                  {
                     const float wr = st.twiddle[(p * (r - 1) + (i - 1)) * 2], wi = st.twiddle[(p * (r - 1) + (i - 1)) * 2 + 1];
                     const float tr = sr * wr - si * wi;
                     si = sr * wi + si * wr;
                     sr = tr;
                  }
                  yr[q + s * (r * p + i)] = sr;
                  yi[q + s * (r * p + i)] = si;
               }
            }
         }
      }

      size_t _n;
      std::vector<Stage> _stages;
      std::vector<float> _re;
      std::vector<float> _im;
   };

   // Real FFT of any length n.
   // forward: n real samples -> n/2+1 bins, unscaled (like numpy / torch rfft with norm="backward").
   // inverse: n/2+1 bins -> n real samples, unscaled (like torch irfft with norm="forward"): inverse(forward(x)) == n * x.
   // The imaginary parts of the DC (and, for even n, Nyquist) bins are ignored, as in torch.
   // An even n is done as a complex FFT of half the length. An instance keeps scratch buffers, so use one per thread.
   class RealFft
   {
   public:
      explicit RealFft(size_t n) : _n(n), _even(n % 2 == 0 && n >= 2), _fft(_even ? n / 2 : n)
      {
         const size_t length = _fft.size();
         _re.resize(length);
         _im.resize(length);
         if (_even)
         {
            const size_t half = n / 2;
            _wr.resize(half + 1);
            _wi.resize(half + 1);
            for (size_t k = 0; k <= half; ++k)
            {
               const double angle = -6.28318530717958647692 * static_cast<double>(k) / static_cast<double>(n);
               _wr[k] = static_cast<float>(std::cos(angle));
               _wi[k] = static_cast<float>(std::sin(angle));
            }
         }
      }

      size_t size() const { return _n; }
      size_t bins() const { return _n / 2 + 1; }

      void forward(const float* in, std::complex<float>* out)
      {
         if (!_even)
         {
            // complex FFT of the full length, imaginary part zero
            std::copy(in, in + _n, _re.begin());
            std::fill(_im.begin(), _im.end(), 0.f);
            _fft.forward(_re.data(), _im.data());
            for (size_t k = 0; k < bins(); ++k)
            {
               out[k] = { _re[k], _im[k] };
            }
            return;
         }

         // z[j] = x[2j] + i x[2j+1]; Z = FFT(z); the spectra of the even and odd samples are
         // E[k] = (Z[k] + conj(Z[M-k])) / 2 and O[k] = (Z[k] - conj(Z[M-k])) / 2i, and X[k] = E[k] + W^k O[k].
         const size_t M = _n / 2;
         for (size_t j = 0; j < M; ++j)
         {
            _re[j] = in[2 * j];
            _im[j] = in[2 * j + 1];
         }
         _fft.forward(_re.data(), _im.data());
         for (size_t k = 0; k <= M; ++k)
         {
            const size_t a = (k == M) ? 0 : k;
            const size_t b = (k == 0) ? 0 : M - k;
            const float zr = _re[a], zi = _im[a];
            const float cr = _re[b], ci = -_im[b]; // conj(Z[M-k])
            const float er = 0.5f * (zr + cr), ei = 0.5f * (zi + ci);
            const float dr = 0.5f * (zr - cr), di = 0.5f * (zi - ci);
            const float orr = di, oi = -dr; // d / i = -i * d
            out[k] = { er + (_wr[k] * orr - _wi[k] * oi), ei + (_wr[k] * oi + _wi[k] * orr) };
         }
      }

      void inverse(const std::complex<float>* in, float* out)
      {
         if (!_even)
         {
            for (size_t k = 0; k < _n; ++k)
            {
               std::complex<float> value;
               if (k < bins())
               {
                  value = in[k];
                  if (k == 0)
                  {
                     value = { value.real(), 0.f };
                  }
               }
               else
               {
                  value = std::conj(in[_n - k]);
               }
               _re[k] = value.real();
               _im[k] = -value.imag(); // conj, to use the forward transform as the inverse
            }
            _fft.forward(_re.data(), _im.data());
            for (size_t j = 0; j < _n; ++j)
            {
               out[j] = _re[j];
            }
            return;
         }

         // Z'[k] = (X[k] + conj(X[M-k])) + i (X[k] - conj(X[M-k])) conj(W^k): twice the spectrum of x[2j] + i x[2j+1].
         // The unscaled inverse transform of Z' is then n * (x[2j] + i x[2j+1]).
         const size_t M = _n / 2;
         for (size_t k = 0; k < M; ++k)
         {
            std::complex<float> x = in[k];
            std::complex<float> y = in[M - k];
            if (k == 0)
            {
               x = { x.real(), 0.f }; // DC and Nyquist are real
               y = { y.real(), 0.f };
            }
            const float er = x.real() + y.real(), ei = x.imag() - y.imag();
            const float dr = x.real() - y.real(), di = x.imag() + y.imag();
            // o = d * conj(W^k)
            const float orr = dr * _wr[k] + di * _wi[k], oi = di * _wr[k] - dr * _wi[k];
            const float zr = er - oi, zi = ei + orr; // e + i o
            _re[k] = zr;
            _im[k] = -zi; // conj
         }
         _fft.forward(_re.data(), _im.data());
         for (size_t j = 0; j < M; ++j)
         {
            out[2 * j] = _re[j];
            out[2 * j + 1] = -_im[j];
         }
      }

   private:
      size_t _n;
      bool _even;
      ComplexFft _fft;
      std::vector<float> _re, _im;
      std::vector<float> _wr, _wi; // W^k = e^{-2 pi i k / n}, k = 0..n/2
   };
}
