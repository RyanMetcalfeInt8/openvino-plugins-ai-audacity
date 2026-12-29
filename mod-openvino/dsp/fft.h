// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ov_dsp
{
   // Real FFT of any length n (mixed radix; fast when n factors into small primes, like 960 = 2^6 * 3 * 5).
   // forward: n real samples -> n/2+1 bins, unscaled (like numpy / torch rfft with norm="backward").
   // inverse: n/2+1 bins -> n real samples, unscaled (like torch irfft with norm="forward"): inverse(forward(x)) == n * x.
   // The imaginary parts of the DC (and, for even n, Nyquist) bins are ignored, as in torch.
   // An instance keeps scratch buffers, so use one per thread.
   class RealFft
   {
   public:
      explicit RealFft(size_t n) : _n(n)
      {
         if (n == 0)
         {
            throw std::invalid_argument("RealFft: size must be positive");
         }

         size_t rest = n;
         for (size_t p = 2; p * p <= rest;)
         {
            if (rest % p == 0)
            {
               _factors.push_back(p);
               rest /= p;
            }
            else
            {
               p += (p == 2) ? 1 : 2;
            }
         }
         if (rest > 1)
         {
            _factors.push_back(rest);
         }

         _twiddle.resize(n);
         for (size_t k = 0; k < n; ++k)
         {
            const double angle = -2.0 * 3.14159265358979323846 * static_cast<double>(k) / static_cast<double>(n);
            _twiddle[k] = { std::cos(angle), std::sin(angle) };
         }
         _a.resize(n);
         _b.resize(n);
      }

      size_t size() const { return _n; }
      size_t bins() const { return _n / 2 + 1; }

      void forward(const float* in, std::complex<float>* out)
      {
         for (size_t i = 0; i < _n; ++i)
         {
            _a[i] = { static_cast<double>(in[i]), 0.0 };
         }
         transform(_a.data(), _b.data(), _n, 1, 0);
         for (size_t k = 0; k < bins(); ++k)
         {
            out[k] = { static_cast<float>(_b[k].real()), static_cast<float>(_b[k].imag()) };
         }
      }

      void inverse(const std::complex<float>* in, float* out)
      {
         // x[j] = sum_k X[k] e^{+2 pi i jk/n} = conj( sum_k conj(X[k]) e^{-2 pi i jk/n} ), with X[n-k] = conj(X[k]).
         for (size_t k = 0; k < _n; ++k)
         {
            std::complex<double> value;
            if (k < bins())
            {
               value = { static_cast<double>(in[k].real()), static_cast<double>(in[k].imag()) };
               if (k == 0 || (_n % 2 == 0 && k == _n / 2))
               {
                  value = { value.real(), 0.0 };
               }
            }
            else
            {
               const auto& mirror = in[_n - k];
               value = { static_cast<double>(mirror.real()), -static_cast<double>(mirror.imag()) };
            }
            _a[k] = std::conj(value);
         }
         transform(_a.data(), _b.data(), _n, 1, 0);
         for (size_t j = 0; j < _n; ++j)
         {
            out[j] = static_cast<float>(_b[j].real());
         }
      }

   private:
      using Complex = std::complex<double>;

      // Decimation in time. in[0], in[stride], ... (n values) -> out[0..n), the DFT of that subsequence.
      void transform(const Complex* in, Complex* out, size_t n, size_t stride, size_t factorIndex)
      {
         if (n == 1)
         {
            out[0] = in[0];
            return;
         }
         const size_t p = _factors[factorIndex];
         const size_t m = n / p;
         for (size_t q = 0; q < p; ++q)
         {
            transform(in + q * stride, out + q * m, m, stride * p, factorIndex + 1);
         }

         // Combine: X[k + r*m] = sum_q W_n^{q (k + r m)} Y_q[k], with W_n = exp(-2 pi i / n) = _twiddle[N/n].
         const size_t step = _n / n;
         Complex temp[64];
         std::vector<Complex> large;
         Complex* column = temp;
         if (p > 64)
         {
            large.resize(p);
            column = large.data();
         }
         for (size_t k = 0; k < m; ++k)
         {
            for (size_t q = 0; q < p; ++q)
            {
               column[q] = out[q * m + k];
            }
            for (size_t r = 0; r < p; ++r)
            {
               const size_t index = k + r * m;
               Complex sum = column[0];
               for (size_t q = 1; q < p; ++q)
               {
                  sum += column[q] * _twiddle[(q * index % n) * step];
               }
               out[index] = sum; // the same slots the column was read from, so this is safe
            }
         }
      }

      size_t _n;
      std::vector<size_t> _factors;
      std::vector<Complex> _twiddle;
      std::vector<Complex> _a;
      std::vector<Complex> _b;
   };
}
