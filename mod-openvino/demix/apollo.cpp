// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include <demix/apollo.h>

#include <stdexcept>

#include "OVStringUtils.h"

namespace ov_demix
{
    Apollo::Apollo(const std::string& model_dir,
        const std::string& device,
        const std::string& cache_dir)
    {
        ov::Core core;

        {
            auto xml_path = FullPath(model_dir, "apollo_fwd.xml");
            auto model = core.read_model(xml_path);

            ov::AnyMap properties = { ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY) };

            if (!cache_dir.empty())
            {
                properties.insert(ov::cache_dir(cache_dir));
            }

            auto compiled_model = core.compile_model(model, device, properties);
            _forward_ir = compiled_model.create_infer_request();

            auto out_shape = _forward_ir.get_output_tensor().get_shape();
            if (out_shape.size() != 4)
            {
                throw std::runtime_error("Apollo: Expected output tensor to have rank 4, but it is "
                    + std::to_string(out_shape.size()));
            }

            _hop_len = out_shape[2] - 1;
            _win_len = _hop_len * 2;

            int64_t num_frames = static_cast<int64_t>(out_shape[3]);
            _chunk_len = (num_frames - 1) * _hop_len - 2 * (_win_len / 2) + _win_len;

            _stft = std::make_unique<ov_dsp::Stft>(static_cast<size_t>(_win_len), static_cast<size_t>(_hop_len),
                ov_dsp::hann_window(static_cast<size_t>(_win_len)), false, ov_dsp::default_threads());
        }
    }

    void Apollo::run(const float* mix, float* out)
    {
        const size_t length = static_cast<size_t>(_chunk_len);
        const size_t bins = static_cast<size_t>(_win_len / 2 + 1);
        const size_t frames = _stft->frames_for(length);

        // The model's input is the spectrogram of both channels as [2, bins, frames, 2] (real and imaginary part
        // last), which is how a complex [2, bins, frames] array is laid out in memory.
        ov::Tensor input = _forward_ir.get_input_tensor();
        if (input.get_size() != 2 * bins * frames * 2)
        {
            throw std::runtime_error("Apollo: unexpected input shape of the model");
        }
        _stft->forward(mix, 2, length, length, reinterpret_cast<std::complex<float>*>(input.data<float>()), bins * frames);

        _forward_ir.infer();

        // The output is [2, 2 (real, imaginary), bins, frames]: back to a complex spectrogram per channel.
        const ov::Tensor output = _forward_ir.get_output_tensor();
        if (output.get_size() != 2 * 2 * bins * frames)
        {
            throw std::runtime_error("Apollo: unexpected output shape of the model");
        }
        const float* est = output.data<float>();
        _spec.resize(2 * bins * frames);
        for (size_t ch = 0; ch < 2; ++ch)
        {
            const float* re = est + (ch * 2) * bins * frames;
            const float* im = est + (ch * 2 + 1) * bins * frames;
            std::complex<float>* dst = _spec.data() + ch * bins * frames;
            for (size_t i = 0; i < bins * frames; ++i)
            {
                dst[i] = { re[i], im[i] };
            }
        }

        _stft->inverse(_spec.data(), 2, frames, bins * frames, 0, out, length);
    }
}
