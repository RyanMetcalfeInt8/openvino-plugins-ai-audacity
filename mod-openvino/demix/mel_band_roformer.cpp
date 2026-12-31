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

#include <openvino/core/graph_util.hpp>
#include <openvino/op/abs.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/maximum.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/reduce_max.hpp>
#include <openvino/op/reduce_l2.hpp>
#include <openvino/op/sqrt.hpp>

#include "OVStringUtils.h"

namespace
{
    // The NPU compiler cannot schedule the model's L2 norms (ReduceL2 over the 384 channels of a [60, 801, 384] tensor) in the
    // context of a transformer block: the compile fails, or with other norm formulations takes hours. As a MatMul with a ones vector
    // it compiles (whole model 141 s with NPUW; OpenVINO 2026.5.1). But the NPU computes in fp16 (range 6e-8 .. 65504), and the
    // squares of the plain sqrt(sum(x * x)) overflow or lose their precision with real music (the band split's output was off by
    // -36 dB), so the norm is computed on x / max|x| (the squares are then 0..1) and scaled back: the same value, mathematically.
    // The epsilon of the norms' clamp (1e-12, which is 0 in fp16) is raised to the smallest normal fp16 number (6.1e-5).
    constexpr float FP16_MIN_NORMAL = 6.103515625e-05f;
    constexpr size_t TRANSFORMER_CHANNELS = 384; // the width of the transformers' norms (the band split's are narrower)

    bool is_transformer_norm(const std::shared_ptr<ov::Node>& node)
    {
        auto reduce = ov::as_type_ptr<ov::op::v4::ReduceL2>(node);
        return reduce && reduce->get_input_partial_shape(0).is_static() && reduce->get_input_shape(0).back() == TRANSFORMER_CHANNELS;
    }

    size_t rewrite_l2_norms(const std::shared_ptr<ov::Model>& model)
    {
        size_t count = 0;
        // The final norm of the model (the end of the residual stream): every other norm comes before it, in any topological order.
        // It is the one that can overflow in fp16 (see below).
        std::shared_ptr<ov::Node> final_norm;
        for (const auto& node : model->get_ordered_ops())
        {
            if (is_transformer_norm(node))
            {
                final_norm = node;
            }
        }
        for (const auto& node : model->get_ordered_ops())
        {
            auto reduce = ov::as_type_ptr<ov::op::v4::ReduceL2>(node);
            if (!reduce || !reduce->get_keep_dims() || !reduce->get_input_partial_shape(0).is_static())
            {
                continue;
            }
            auto axes = ov::as_type_ptr<ov::op::v0::Constant>(reduce->input_value(1).get_node_shared_ptr());
            const auto shape = reduce->get_input_shape(0);
            if (!axes || shape.empty())
            {
                continue;
            }
            const auto axes_values = axes->cast_vector<int64_t>();
            if (axes_values.size() != 1 || (axes_values[0] != -1 && axes_values[0] != static_cast<int64_t>(shape.size()) - 1))
            {
                continue;
            }
            const auto x = reduce->input_value(0);
            const size_t channels = shape.back();
            const auto type = x.get_element_type();
            auto ones = ov::op::v0::Constant::create(type, ov::Shape{ channels, 1 }, std::vector<float>(channels, 1.0f));
            std::shared_ptr<ov::Node> norm;
            if (channels == TRANSFORMER_CHANNELS)
            {
                // the norms of the transformers: x * x summed by a MatMul (this is what the NPU compiler schedules; the data-dependent
                // scaling below does not compile there, in the context of a transformer block)
                if (node == final_norm)
                {
                    // The last norm is scaled by 1/8: its activations can pass 255 (dereverb: 317 with music), where x * x overflows
                    // fp16 (on the GPU). The scaling costs a pass over the tensor, so the other norms (below 60) have none; see
                    // mel_band_norms.py.
                    auto scaled = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(type, ov::Shape{}, { 0.125f }));
                    norm = std::make_shared<ov::op::v1::Multiply>(
                        std::make_shared<ov::op::v0::Sqrt>(std::make_shared<ov::op::v0::MatMul>(
                            std::make_shared<ov::op::v1::Multiply>(scaled, scaled), ones, false, false)),
                        ov::op::v0::Constant::create(type, ov::Shape{}, { 8.0f }));
                }
                else
                {
                    norm = std::make_shared<ov::op::v0::Sqrt>(
                        std::make_shared<ov::op::v0::MatMul>(std::make_shared<ov::op::v1::Multiply>(x, x), ones, false, false));
                }
            }
            else
            {
                // the 60 small norms of the band split, which see the STFT itself (values from 1e-3 to 150)
                auto peak = std::make_shared<ov::op::v1::ReduceMax>(std::make_shared<ov::op::v0::Abs>(x), reduce->input_value(1), true);
                auto safe_peak = std::make_shared<ov::op::v1::Maximum>(peak, ov::op::v0::Constant::create(type, ov::Shape{}, { 1e-4f }));
                auto unit = std::make_shared<ov::op::v1::Divide>(x, safe_peak);
                auto sum = std::make_shared<ov::op::v0::MatMul>(std::make_shared<ov::op::v1::Multiply>(unit, unit), ones, false, false);
                norm = std::make_shared<ov::op::v1::Multiply>(safe_peak, std::make_shared<ov::op::v0::Sqrt>(sum));
            }
            norm->set_friendly_name(reduce->get_friendly_name());

            // the epsilon of the clamp that follows
            for (const auto& target : reduce->output(0).get_target_inputs())
            {
                auto clamp = ov::as_type_ptr<ov::op::v1::Maximum>(target.get_node()->shared_from_this());
                if (!clamp)
                {
                    continue;
                }
                const size_t other = 1 - target.get_index();
                auto epsilon = ov::as_type_ptr<ov::op::v0::Constant>(clamp->input_value(other).get_node_shared_ptr());
                if (!epsilon || ov::shape_size(epsilon->get_shape()) != 1)
                {
                    continue;
                }
                if (std::abs(epsilon->cast_vector<float>()[0]) < FP16_MIN_NORMAL)
                {
                    clamp->input(other).replace_source_output(
                        ov::op::v0::Constant::create(epsilon->get_element_type(), epsilon->get_shape(), { FP16_MIN_NORMAL })->output(0));
                }
            }
            ov::replace_node(reduce, norm);
            ++count;
        }
        if (count)
        {
            model->validate_nodes_and_infer_types();
        }
        return count;
    }
}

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
            const bool npu = device.rfind("NPU", 0) == 0;
            if ((npu && !std::getenv("OPENVINO_AI_NPU_NO_NORM_REWRITE")) || std::getenv("OPENVINO_AI_FORCE_NORM_REWRITE")) // (the latter: to test on the CPU)
            {
                rewrite_l2_norms(model);
            }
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
