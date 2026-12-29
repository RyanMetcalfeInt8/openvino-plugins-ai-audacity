// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include <demix/mdx23c.h>

#include <stdexcept>

#include "OVStringUtils.h"

namespace ov_demix
{
   namespace
   {
      constexpr size_t N_FFT = 2048;
      constexpr size_t HOP_LENGTH = 512;
      constexpr size_t DIM_F = 1024; // the frequency bins the model takes: the lowest ones
   }

   MDX23C::MDX23C(const std::string& model_dir,
        const std::string& device,
        const std::string& cache_dir)
    {
        ov::Core core;

        {
            auto xml_path = FullPath(model_dir, "mdx23c_fwd.xml");
            auto model = core.read_model(xml_path);

            ov::AnyMap properties = { ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY) };

            if (!cache_dir.empty())
            {
                properties.insert(ov::cache_dir(cache_dir));
            }

            auto compiled_model = core.compile_model(model, device, properties);
            _forward_ir = compiled_model.create_infer_request();

            auto out_shape = _forward_ir.get_output_tensor().get_shape();
            if (out_shape.size() != 5)
            {
               throw std::runtime_error("MDX23C: Expected output tensor to have rank 5, but it is "
                  + std::to_string(out_shape.size()));
            }

            _num_instruments = out_shape[1];

            _stft = std::make_unique<ov_dsp::Stft>(N_FFT, HOP_LENGTH, ov_dsp::hann_window(N_FFT), false, ov_dsp::default_threads());
        }
    }

    void MDX23C::run(const float* mix, float* out)
    {
        const size_t length = static_cast<size_t>(_chunk_len);
        const size_t bins = N_FFT / 2 + 1;
        const size_t frames = _stft->frames_for(length);
        const size_t S = static_cast<size_t>(_num_instruments);

        // The spectrogram of both channels, as the model's input [1, 4, dim_f, frames]: for each channel its real
        // part, then its imaginary part; the lowest dim_f bins.
        ov::Tensor input = _forward_ir.get_input_tensor();
        const auto in_shape = input.get_shape();
        if (in_shape.size() != 4 || in_shape[1] != 4 || in_shape[2] != DIM_F || in_shape[3] != frames)
        {
            throw std::runtime_error("MDX23C: unexpected input shape of the model");
        }
        _spec.resize(2 * bins * frames);
        _stft->forward(mix, 2, length, length, _spec.data(), bins * frames);
        float* x = input.data<float>();
        for (size_t ch = 0; ch < 2; ++ch)
        {
            for (size_t f = 0; f < DIM_F; ++f)
            {
                const std::complex<float>* src = _spec.data() + (ch * bins + f) * frames;
                float* re = x + ((ch * 2) * DIM_F + f) * frames;
                float* im = x + ((ch * 2 + 1) * DIM_F + f) * frames;
                for (size_t t = 0; t < frames; ++t)
                {
                    re[t] = src[t].real();
                    im[t] = src[t].imag();
                }
            }
        }

        _forward_ir.infer();

        // The output [1, S, 4, dim_f, frames] back to a spectrogram per stem and channel; the bins above dim_f are zero.
        const ov::Tensor output = _forward_ir.get_output_tensor();
        if (output.get_size() != S * 4 * DIM_F * frames)
        {
            throw std::runtime_error("MDX23C: unexpected output shape of the model");
        }
        const float* y = output.data<float>();
        _spec.assign(S * 2 * bins * frames, std::complex<float>{});
        for (size_t s = 0; s < S; ++s)
        {
            for (size_t ch = 0; ch < 2; ++ch)
            {
                for (size_t f = 0; f < DIM_F; ++f)
                {
                    const float* re = y + ((s * 4 + ch * 2) * DIM_F + f) * frames;
                    const float* im = y + ((s * 4 + ch * 2 + 1) * DIM_F + f) * frames;
                    std::complex<float>* dst = _spec.data() + ((s * 2 + ch) * bins + f) * frames;
                    for (size_t t = 0; t < frames; ++t)
                    {
                        dst[t] = { re[t], im[t] };
                    }
                }
            }
        }

        // the signal: (frames - 1) * hop_length == the chunk length
        _stft->inverse(_spec.data(), S * 2, frames, bins * frames, length, out, length);
    }
}
