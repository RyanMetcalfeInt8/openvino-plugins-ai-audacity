// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "demix/htdemucs.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "OVStringUtils.h"

namespace ov_demix
{
    namespace
    {
        constexpr int64_t HOP = 1024;       // hl
        constexpr int64_t NFFT = 4096;
        constexpr int64_t SPEC_PAD = HOP / 2 * 3;

        // mean and (unbiased, like torch.std) standard deviation of n values
        void meanAndStd(const float* x, size_t n, double& mean, double& stddev)
        {
            double sum = 0.0;
            for (size_t i = 0; i < n; ++i)
            {
                sum += x[i];
            }
            mean = sum / static_cast<double>(n);
            double squares = 0.0;
            for (size_t i = 0; i < n; ++i)
            {
                const double d = x[i] - mean;
                squares += d * d;
            }
            stddev = std::sqrt(squares / static_cast<double>(n - 1));
        }

        // The padded signal of 'pad1d': reflect padding, with some zeros added first if the signal is too short to reflect.
        std::vector<float> pad1d(const float* x, int64_t rows, int64_t length, int64_t padding_left, int64_t padding_right)
        {
            int64_t extra_pad_left = 0, extra_pad_right = 0;
            const int64_t max_pad = std::max(padding_left, padding_right);
            if (length <= max_pad)
            {
                const int64_t extra_pad = max_pad - length + 1;
                extra_pad_right = std::min(padding_right, extra_pad);
                extra_pad_left = extra_pad - extra_pad_right;
                padding_left -= extra_pad_left;
                padding_right -= extra_pad_right;
            }

            const int64_t base = extra_pad_left + length + extra_pad_right; // length after the zeros
            const int64_t out_length = padding_left + base + padding_right;
            std::vector<float> out(static_cast<size_t>(rows * out_length));
            std::vector<float> row(static_cast<size_t>(base), 0.f);
            for (int64_t r = 0; r < rows; ++r)
            {
                std::copy(x + r * length, x + (r + 1) * length, row.begin() + extra_pad_left);
                float* dst = out.data() + r * out_length;
                std::copy(row.begin(), row.end(), dst + padding_left);
                for (int64_t i = 0; i < padding_left; ++i)
                {
                    dst[i] = row[padding_left - i];
                }
                for (int64_t i = 0; i < padding_right; ++i)
                {
                    dst[padding_left + base + i] = row[base - 2 - i];
                }
            }
            return out;
        }
    }

    HTDemucs::HTDemucs(const std::string& model_dir, const std::string& device, const std::string& cache_dir)
    {
        ov::Core core;

        auto xml_path = FullPath(model_dir, "htdemucs_fwd.xml");
        auto model = core.read_model(xml_path);

        ov::AnyMap properties = { ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY) };

        if (!cache_dir.empty())
        {
            properties.insert(ov::cache_dir(cache_dir));
        }

        auto compiled_model = core.compile_model(model, device, properties);
        _forward_ir = compiled_model.create_infer_request();

        auto xt_out_shape = _forward_ir.get_tensor("xt_out").get_shape();
        if (xt_out_shape.size() != 3)
        {
            throw std::runtime_error("HTDemucs: Expected xt tensor to have rank 3, but it is "
                + std::to_string(xt_out_shape.size()));
        }
        _chunk_size = static_cast<int64_t>(xt_out_shape[2]);

        if (xt_out_shape[1] % 2 != 0)
        {
            throw std::runtime_error("HTDemucs: Expected xt tensor shape[1] to be divisible by 2. It is"
                + std::to_string(xt_out_shape[1]));
        }
        _num_instruments = xt_out_shape[1] / 2;

        _stft = std::make_unique<ov_dsp::Stft>(NFFT, HOP, ov_dsp::hann_window(NFFT), true, ov_dsp::default_threads());
    }

    void HTDemucs::run(const float* mix, float* out)
    {
        const int64_t length = _chunk_size;
        const int64_t S = _num_instruments;

        // The spectrogram of the signal, padded so that the number of frames is the signal's length / hop_length (when
        // divisible): padding by 1/4th of the kernel size (nfft), which torch.stft can't do itself.
        const int64_t le = static_cast<int64_t>(std::ceil(static_cast<float>(length) / static_cast<float>(HOP)));
        const auto padded = pad1d(mix, 2, length, SPEC_PAD, SPEC_PAD + le * HOP - length);
        const int64_t padded_length = length + 2 * SPEC_PAD + le * HOP - length;

        const size_t bins = static_cast<size_t>(NFFT / 2 + 1);
        const size_t frames = _stft->frames_for(static_cast<size_t>(padded_length));
        _spec.resize(2 * bins * frames);
        _stft->forward(padded.data(), 2, static_cast<size_t>(padded_length), static_cast<size_t>(padded_length), _spec.data(), bins * frames);

        ov::Tensor x_tensor = _forward_ir.get_tensor("x");
        ov::Tensor xt_tensor = _forward_ir.get_tensor("xt");
        const auto x_shape = x_tensor.get_shape(); // [1, 4, Fq, T]
        const size_t Fq = x_shape[2], T = x_shape[3];
        if (x_shape.size() != 4 || x_shape[1] != 4 || Fq + 1 != bins || static_cast<int64_t>(T) != le || xt_tensor.get_size() != static_cast<size_t>(2 * length))
        {
            throw std::runtime_error("HTDemucs: unexpected input shapes of the model");
        }

        // x = the complex spectrogram as channels (left re, left im, right re, right im): the frequencies without the
        // top one, the frames 2 .. 2 + le. Then normalized (over everything).
        float* x = x_tensor.data<float>();
        for (size_t ch = 0; ch < 2; ++ch)
        {
            for (size_t k = 0; k < Fq; ++k)
            {
                const std::complex<float>* src = _spec.data() + (ch * bins + k) * frames + 2;
                float* re = x + ((ch * 2) * Fq + k) * T;
                float* im = x + ((ch * 2 + 1) * Fq + k) * T;
                for (size_t t = 0; t < T; ++t)
                {
                    re[t] = src[t].real();
                    im[t] = src[t].imag();
                }
            }
        }
        const size_t x_count = x_tensor.get_size();
        double mean, std_dev;
        meanAndStd(x, x_count, mean, std_dev);
        const float mean_f = static_cast<float>(mean), std_f = static_cast<float>(std_dev);
        for (size_t i = 0; i < x_count; ++i)
        {
            x[i] = (x[i] - mean_f) / (1e-5f + std_f);
        }

        // the time branch input: the signal, normalized
        float* xt = xt_tensor.data<float>();
        double mean_t, std_t;
        meanAndStd(mix, static_cast<size_t>(2 * length), mean_t, std_t);
        const float mean_t_f = static_cast<float>(mean_t), std_t_f = static_cast<float>(std_t);
        for (int64_t i = 0; i < 2 * length; ++i)
        {
            xt[i] = (mix[i] - mean_t_f) / (1e-5f + std_t_f);
        }

        _forward_ir.infer();

        const float* x_out = _forward_ir.get_tensor("x_out").data<float>();   // [1, S * 4, Fq, T]
        const float* xt_out = _forward_ir.get_tensor("xt_out").data<float>(); // [1, S * 2, length]

        // frequency branch: back to a complex spectrogram per stem and channel (x * std + mean), with the frames and the
        // top frequency that were cut off as zeros
        const size_t out_frames = T + 4;
        auto& z = _z;
        z.assign(static_cast<size_t>(S * 2) * bins * out_frames, std::complex<float>{});
        for (int64_t s = 0; s < S; ++s)
        {
            for (size_t ch = 0; ch < 2; ++ch)
            {
                for (size_t k = 0; k < Fq; ++k)
                {
                    const float* re = x_out + ((static_cast<size_t>(s) * 4 + ch * 2) * Fq + k) * T;
                    const float* im = x_out + ((static_cast<size_t>(s) * 4 + ch * 2 + 1) * Fq + k) * T;
                    std::complex<float>* dst = z.data() + ((static_cast<size_t>(s) * 2 + ch) * bins + k) * out_frames + 2;
                    for (size_t t = 0; t < T; ++t)
                    {
                        dst[t] = { re[t] * std_f + mean_f, im[t] * std_f + mean_f };
                    }
                }
            }
        }

        const int64_t inverse_length = HOP * static_cast<int64_t>(std::ceil(static_cast<float>(length) / static_cast<float>(HOP))) + 2 * SPEC_PAD;
        auto& y = _y;
        y.resize(static_cast<size_t>(S * 2) * static_cast<size_t>(inverse_length));
        _stft->inverse(z.data(), static_cast<size_t>(S * 2), out_frames, bins * out_frames, static_cast<size_t>(inverse_length), y.data(),
            static_cast<size_t>(inverse_length));

        // x = xt * stdt + meant + (the frequency branch, without the padding)
        for (int64_t row = 0; row < S * 2; ++row)
        {
            const float* freq = y.data() + row * inverse_length + SPEC_PAD;
            const float* time = xt_out + row * length;
            float* dst = out + row * length;
            for (int64_t j = 0; j < length; ++j)
            {
                dst[j] = (time[j] * std_t_f + mean_t_f) + freq[j];
            }
        }
    }
}
