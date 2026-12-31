// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "denseunet.h"
#include "utils/perf_log.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace ov_noise_suppression
{
   DenseUnet::DenseUnet(const std::string& model_path, const std::string& device, const std::string& cache_dir)
   {
      ov_perf::LoadScope load_scope("DenseUNet [" + device + "]");
      _core = std::make_shared<ov::Core>();
      if (!cache_dir.empty())
      {
         _core->set_property(ov::cache_dir(cache_dir));
      }

      auto model = _core->read_model(model_path);
      _compiled_model = _core->compile_model(model, device, {});

      // One inference (all zeros) to read the model's constant outputs.
      auto infer_request = _compiled_model.create_infer_request();
      infer_request.infer();
      for (const auto& output : _compiled_model.outputs())
      {
         if (output.get_any_name() == "freq")
         {
            _sample_rate = infer_request.get_tensor("freq").data<int>()[0];
         }
      }
   }

   bool DenseUnet::filter(const float* input, size_t num_samples, std::vector<float>& output,
      ProgressCallbackFunc callback, void* callback_user)
   {
      auto infer_request = _compiled_model.create_infer_request();
      const auto inputs = _compiled_model.inputs();
      const auto outputs = _compiled_model.outputs();

      // the (input, output) names of each state
      std::vector<std::pair<std::string, std::string>> states;
      for (const auto& port : inputs)
      {
         const std::string input_state_name = port.get_any_name();
         if (input_state_name.find("inp_state_") == std::string::npos)
         {
            continue;
         }

         std::string output_state_name = input_state_name;
         output_state_name.replace(0, 3, "out");
         if (std::none_of(outputs.begin(), outputs.end(), [&](const ov::Output<const ov::Node>& candidate)
            { return candidate.get_any_name() == output_state_name; }))
         {
            throw std::runtime_error("model output state name does not correspond input state name");
         }
         states.emplace_back(input_state_name, output_state_name);
      }
      if (states.empty())
      {
         throw std::runtime_error("no expected model state inputs found");
      }

      const std::string input_name("input");
      const ov::Shape input_shape = _compiled_model.input(input_name).get_shape();
      if (input_shape.size() < 2 || input_shape[1] == 0)
      {
         throw std::runtime_error("Noise suppression model has an invalid input shape");
      }
      const size_t block_size = input_shape[1];

      // The delay of the model is a constant output.
      int delay = 0;
      infer_request.infer();
      if (std::any_of(outputs.begin(), outputs.end(),
         [](const ov::Output<const ov::Node>& port) { return port.get_any_name() == "delay"; }))
      {
         delay = infer_request.get_tensor("delay").data<int>()[0];
      }

      const size_t iterations = 1 + ((num_samples + static_cast<size_t>(std::max(delay, 0))) / block_size);
      std::vector<float> padded_input(block_size * iterations, 0.f);
      std::copy(input, input + num_samples, padded_input.begin());
      std::vector<float> padded_output(padded_input.size());

      for (size_t iteration = 0; iteration < iterations; ++iteration)
      {
         infer_request.set_tensor(input_name,
            ov::Tensor(ov::element::f32, input_shape, padded_input.data() + iteration * block_size));

         for (const auto& [input_state_name, output_state_name] : states)
         {
            if (iteration == 0)
            {
               // first block: the state is zero
               ov::Tensor state(ov::element::f32, _compiled_model.input(input_state_name).get_shape());
               std::memset(state.data(), 0, state.get_byte_size());
               infer_request.set_tensor(input_state_name, state);
            }
            else
            {
               // the state that the previous block ended with
               infer_request.set_tensor(input_state_name, infer_request.get_tensor(output_state_name));
            }
         }

         infer_request.infer();
         std::memcpy(padded_output.data() + iteration * block_size, infer_request.get_tensor("output").data<float>(),
            block_size * sizeof(float));

         if (callback && !callback(static_cast<float>(iteration + 1) / static_cast<float>(iterations), callback_user))
         {
            return false;
         }
      }

      output.assign(padded_output.begin(), padded_output.begin() + num_samples);
      return true;
   }
}
