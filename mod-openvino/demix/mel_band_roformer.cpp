// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include <demix/mel_band_roformer.h>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <exception>
#include <string>
#include <stdexcept>
#include <vector>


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

            ov::CompiledModel compiled_model;
            // (The model's L2 norms are rewritten at export time, see Music-Source-Separation-Training/openvino_conversion/
            // mel_band_norms.py: an IR exported without that does not compile on the NPU in reasonable time.)
            const bool npu = device.rfind("NPU", 0) == 0;
            if (npu && !std::getenv("OPENVINO_AI_NPU_NO_NPUW"))
            {
                // NPUW compiles the 6 repeated transformer blocks once, in parallel: 140 s, where the plain compile of the same model
                // takes 27 min and 8 GB, and, if the NPU compiler cannot schedule something, hours (measured with OpenVINO 2026.5.1).
                // There is no fallback to the plain compile: it would run for that long without a way to show the progress, so a
                // failure is reported as such. (OPENVINO_AI_NPU_NO_NPUW=1 selects the plain compile.)
                try
                {
                    auto npuw_properties = properties;
                    npuw_properties.insert({ {"NPU_USE_NPUW", "YES"}, {"NPUW_DEVICES", "NPU"}, {"NPUW_FOLD", "YES"},
                        {"NPUW_PARALLEL_COMPILE", "YES"} });
                    // OPENVINO_AI_NPUW_EXTRA="NAME=VALUE,NAME=VALUE": more NPUW properties, to experiment with
                    if (const char* extra = std::getenv("OPENVINO_AI_NPUW_EXTRA"))
                    {
                        std::string list(extra);
                        size_t begin = 0;
                        while (begin < list.size())
                        {
                            const size_t end = std::min(list.find(',', begin), list.size());
                            const std::string item = list.substr(begin, end - begin);
                            const size_t equals = item.find('=');
                            if (equals != std::string::npos)
                            {
                                npuw_properties[item.substr(0, equals)] = item.substr(equals + 1);
                            }
                            begin = end + 1;
                        }
                    }
                    compiled_model = core.compile_model(model, device, npuw_properties);
                }
                catch (const std::exception& e)
                {
                    throw std::runtime_error(std::string("MelBandRoformer: compiling the model for the NPU failed: ") + e.what());
                }
            }
            else
            {
                compiled_model = core.compile_model(model, device, properties);
            }
            _forward_ir = compiled_model.create_infer_request();
        }

        {
            auto xml_path = FullPath(model_dir, "mel_band_post.xml");
            auto model = core.read_model(xml_path);

            auto compiled_model = core.compile_model(model, "CPU");
            _post_ir = compiled_model.create_infer_request();
        }

        try
        {
            _pre_ir.set_tensor("stft_repr", _forward_ir.get_input_tensor());
            _pre_writes_forward_input = true;
        }
        catch (const std::exception&)
        {
            _pre_writes_forward_input = false; // (run() copies the spectrogram)
        }
    }

    void MelBandRoformer::run(const float* mix, float* out)
    {
        const size_t samples = static_cast<size_t>(chunk_size());
        // the model's input is [1, 2, chunk_size]; the mix is used in place
        ov::Tensor arr_ov(ov::element::f32, ov::Shape{ 1, 2, samples }, const_cast<float*>(mix));

        // OPENVINO_AI_DEMIX_TIMING=1: the time of each step, on stderr
        static const bool timing = std::getenv("OPENVINO_AI_DEMIX_TIMING") != nullptr;
        auto t0 = std::chrono::steady_clock::now();
        auto lap = [&](const char* what)
        {
            if (timing)
            {
                const auto t1 = std::chrono::steady_clock::now();
                std::fprintf(stderr, "[demix timing] %s %.3f s\n", what, std::chrono::duration<double>(t1 - t0).count());
                t0 = t1;
            }
        };

        _pre_ir.set_input_tensor(arr_ov);
        _pre_ir.infer();
        lap("pre (CPU)");

        auto stft_repr_ov = _pre_ir.get_tensor("stft_repr");   // (the forward model's input tensor, if _pre_writes_forward_input)
        auto stft_window_ov = _pre_ir.get_tensor("stft_window");

        if (!_pre_writes_forward_input)
        {
            // Copy into the tensor that the request allocated, instead of set_input_tensor: on the NPU a tensor set from outside
            // may be mapped again for every inference.
            auto forward_input = _forward_ir.get_input_tensor();
            if (forward_input.get_byte_size() != stft_repr_ov.get_byte_size())
            {
                throw std::runtime_error("MelBandRoformer: unexpected size of the spectrogram");
            }
            std::memcpy(forward_input.data(), stft_repr_ov.data(), forward_input.get_byte_size());
            lap("copy to the forward model's input");
        }

        _forward_ir.infer();
        lap("forward");

        auto masks_ov = _forward_ir.get_tensor("masks");

        _post_ir.set_tensor("stft_repr", stft_repr_ov);
        _post_ir.set_tensor("masks", masks_ov);
        _post_ir.set_tensor("stft_window", stft_window_ov);
        _post_ir.infer();
        lap("post (CPU)");

        auto recon_ov = _post_ir.get_tensor("recon");
        if (recon_ov.get_size() != 2 * samples)
        {
            throw std::runtime_error("MelBandRoformer: unexpected size of the reconstructed audio");
        }
        std::memcpy(out, recon_ov.data<float>(), 2 * samples * sizeof(float));
    }
}
