// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include <demix/mel_band_roformer.h>
#include <cstring>
#include <stdexcept>

#include "OVStringUtils.h"

namespace ov_demix
{
    MelBandRoformer::MelBandRoformer(const std::string& model_dir,
        const std::string& device,
        const std::string& cache_dir,
        DemixModel::PadMode pad_mode)
        : _pad_mode(pad_mode)
    {
        ov::Core core;

        {
            auto xml_path = FullPath(model_dir, "mel_band_pre.xml");
            auto model = core.read_model(xml_path);

            auto compiled_model = core.compile_model(model, "CPU");
            _pre_ir = compiled_model.create_infer_request();
        }

        {
            auto xml_path = FullPath(model_dir, "mel_band_fwd.xml");
            auto model = core.read_model(xml_path);

            ov::AnyMap properties = { ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY) };

            if (!cache_dir.empty())
            {
                properties.insert(ov::cache_dir(cache_dir));
            }

            auto compiled_model = core.compile_model(model, device, properties);
            _forward_ir = compiled_model.create_infer_request();
        }

        {
            auto xml_path = FullPath(model_dir, "mel_band_post.xml");
            auto model = core.read_model(xml_path);

            auto compiled_model = core.compile_model(model, "CPU");
            _post_ir = compiled_model.create_infer_request();
        }
    }

    void MelBandRoformer::run(const float* mix, float* out)
    {
        const size_t samples = static_cast<size_t>(chunk_size());
        // the model's input is [1, 2, chunk_size]; the mix is used in place
        ov::Tensor arr_ov(ov::element::f32, ov::Shape{ 1, 2, samples }, const_cast<float*>(mix));

        _pre_ir.set_input_tensor(arr_ov);
        _pre_ir.infer();

        auto stft_repr_ov = _pre_ir.get_tensor("stft_repr");
        auto stft_window_ov = _pre_ir.get_tensor("stft_window");

        _forward_ir.set_input_tensor(stft_repr_ov);
        _forward_ir.infer();

        auto masks_ov = _forward_ir.get_tensor("masks");

        _post_ir.set_tensor("stft_repr", stft_repr_ov);
        _post_ir.set_tensor("masks", masks_ov);
        _post_ir.set_tensor("stft_window", stft_window_ov);
        _post_ir.infer();

        auto recon_ov = _post_ir.get_tensor("recon");
        if (recon_ov.get_size() != 2 * samples)
        {
            throw std::runtime_error("MelBandRoformer: unexpected size of the reconstructed audio");
        }
        std::memcpy(out, recon_ov.data<float>(), 2 * samples * sizeof(float));
    }
}
