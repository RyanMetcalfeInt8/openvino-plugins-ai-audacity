// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only
#include "dfnet_model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "OVStringUtils.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace ov_deepfilternet
{
   using Complex = std::complex<float>;

   static inline Complex multiply(Complex a, Complex b)
   {
      return { a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real() };
   }

   DFNetModel::DFNetModel(std::string model_folder, std::string device, ModelSelection model_selection,
      std::optional<std::string> openvino_cache_dir, const std::vector<int64_t>& erb_widths, int64_t lookahead, int64_t nb_df)
      : _num_erb_bands(static_cast<int64_t>(erb_widths.size())), _lookahead(lookahead), _nb_df(nb_df)
   {
      // Every band covers a run of consecutive STFT bins. Each bin's mask value is its band's (the inverse
      // of the ERB filterbank, which averages the bins of a band).
      for (int64_t band = 0; band < _num_erb_bands; ++band)
      {
         for (int64_t i = 0; i < erb_widths[band]; ++i)
         {
            _erb_band_of_freq.push_back(band);
         }
      }
      _num_freqs = static_cast<int64_t>(_erb_band_of_freq.size());

      _bDF3 = (model_selection == ModelSelection::DEEPFILTERNET3);

      _core = std::make_shared< ov::Core >();

      if (openvino_cache_dir && !openvino_cache_dir->empty())
      {
         _core->set_property(ov::cache_dir(*openvino_cache_dir));
      }

      _num_hops = 3002;
      const int64_t emb_size = _bDF3 ? 512 : 256;

      //enc
      {
         auto model = _core->read_model(FullPath(model_folder, "enc.xml"));

         std::map<ov::Output<ov::Node>, ov::PartialShape> port_to_shape;
         port_to_shape[model->input("feat_erb")] = { 1, 1, _num_hops, _num_erb_bands };
         port_to_shape[model->input("feat_spec")] = { 1, 2, _num_hops, _nb_df };
         model->reshape(port_to_shape);

         auto compiledModel = _core->compile_model(model, device);
         _infer_request_enc = compiledModel.create_infer_request();
      }

      //erb_dec
      {
         auto model = _core->read_model(FullPath(model_folder, "erb_dec.xml"));

         std::map<ov::Output<ov::Node>, ov::PartialShape> port_to_shape;
         port_to_shape[model->input("emb")] = { 1, _num_hops, emb_size };
         port_to_shape[model->input("e3")] = { 1, 64, _num_hops, 8 };
         port_to_shape[model->input("e2")] = { 1, 64, _num_hops, 8 };
         port_to_shape[model->input("e1")] = { 1, 64, _num_hops, 16 };
         port_to_shape[model->input("e0")] = { 1, 64, _num_hops, _num_erb_bands };
         model->reshape(port_to_shape);

         auto compiledModel = _core->compile_model(model, device);
         _infer_request_erb_dec = compiledModel.create_infer_request();

         //'link' the output of enc directly to the input of erb_dec
         _infer_request_erb_dec.set_tensor("emb", _infer_request_enc.get_tensor("emb"));
         _infer_request_erb_dec.set_tensor("e3", _infer_request_enc.get_tensor("e3"));
         _infer_request_erb_dec.set_tensor("e2", _infer_request_enc.get_tensor("e2"));
         _infer_request_erb_dec.set_tensor("e1", _infer_request_enc.get_tensor("e1"));
         _infer_request_erb_dec.set_tensor("e0", _infer_request_enc.get_tensor("e0"));
      }

      //df_dec
      {
         auto model = _core->read_model(FullPath(model_folder, "df_dec.xml"));

         std::map<ov::Output<ov::Node>, ov::PartialShape> port_to_shape;
         port_to_shape[model->input("emb")] = { 1, _num_hops, emb_size };
         port_to_shape[model->input("c0")] = { 1, 64, _num_hops, _nb_df };
         model->reshape(port_to_shape);

         auto compiledModel = _core->compile_model(model, device);
         _infer_request_df_dec = compiledModel.create_infer_request();

         _infer_request_df_dec.set_tensor("emb", _infer_request_enc.get_tensor("emb"));
         _infer_request_df_dec.set_tensor("c0", _infer_request_enc.get_tensor("c0"));
      }
   }

   std::vector<Complex> DFNetModel::forward(const std::vector<Complex>& spec, const std::vector<float>& feat_erb,
      const std::vector<Complex>& feat_spec, bool post_filter)
   {
      const size_t T = static_cast<size_t>(_num_hops);
      const size_t F = static_cast<size_t>(_num_freqs);
      const size_t B = static_cast<size_t>(_num_erb_bands);
      const size_t D = static_cast<size_t>(_nb_df);
      const size_t order = static_cast<size_t>(_df_order);
      const size_t lookahead = static_cast<size_t>(_lookahead);

      if (spec.size() != T * F || feat_erb.size() != T * B || feat_spec.size() != T * D)
      {
         throw std::invalid_argument("DFNetModel::forward: the inputs must have num_static_hops() frames");
      }

      //enc. The encoder sees the features 'lookahead' frames ahead (zeros past the end).
      {
         float* erb = _infer_request_enc.get_tensor("feat_erb").data<float>();   // [1, 1, T, B]
         float* sp = _infer_request_enc.get_tensor("feat_spec").data<float>();   // [1, 2, T, D]
         for (size_t t = 0; t < T; ++t)
         {
            const size_t src = t + lookahead;
            for (size_t b = 0; b < B; ++b)
            {
               erb[t * B + b] = (src < T) ? feat_erb[src * B + b] : 0.f;
            }
            for (size_t f = 0; f < D; ++f)
            {
               const Complex v = (src < T) ? feat_spec[src * D + f] : Complex{};
               sp[t * D + f] = v.real();
               sp[(T + t) * D + f] = v.imag();
            }
         }

         _infer_request_enc.infer();

         //note: remember, the output tensors of _infer_request_enc are set as input tensors for
         // both _infer_request_erb_dec and _infer_request_df_dec, which is why you don't see me explictly
         // grabbing the output of the above infer, and copying them to the input tensors for the other
         // infer_requests.
      }

      // ERB decoder: a gain per ERB band and frame, applied to every bin of the band.
      std::vector<Complex> masked(spec.size());
      {
         _infer_request_erb_dec.infer();
         auto m_tensor = _infer_request_erb_dec.get_tensor("m");
         if (m_tensor.get_size() != T * B)
         {
            throw std::runtime_error("DFNetModel: unexpected size of the ERB mask");
         }
         const float* m = m_tensor.data<float>();   // [1, 1, T, B]
         for (size_t t = 0; t < T; ++t)
         {
            for (size_t f = 0; f < F; ++f)
            {
               const float gain = m[t * B + static_cast<size_t>(_erb_band_of_freq[f])];
               masked[t * F + f] = { spec[t * F + f].real() * gain, spec[t * F + f].imag() * gain };
            }
         }
      }

      // Deep filtering decoder: per frame and bin, the coefficients of an 'order'-tap complex filter over neighboring frames.
      _infer_request_df_dec.infer();
      auto coefs_tensor = _infer_request_df_dec.get_tensor("coefs");
      if (coefs_tensor.get_size() != T * D * order * 2)
      {
         throw std::runtime_error("DFNetModel: unexpected size of the deep filter coefficients");
      }
      const float* coefs = coefs_tensor.data<float>();   // [1, T, D, order * 2]: re, im of each tap

      // DeepFilterNet3 filters the noisy spectrum (and takes the masked one above the filtered bins);
      // DeepFilterNet2 filters the masked spectrum.
      const std::vector<Complex>& source = _bDF3 ? spec : masked;
      std::vector<Complex> enhanced = masked;
      for (size_t t = 0; t < T; ++t)
      {
         for (size_t f = 0; f < D; ++f)
         {
            const float* c = coefs + (t * D + f) * order * 2;
            Complex sum{};
            for (size_t n = 0; n < order; ++n)
            {
               // tap n looks at frame t + n - lookahead
               if (t + n < lookahead || t + n - lookahead >= T)
               {
                  continue;
               }
               const Complex s = source[(t + n - lookahead) * F + f];
               sum += multiply(s, { c[2 * n], c[2 * n + 1] });
            }
            enhanced[t * F + f] = sum;
         }
      }

      if (_bDF3 && post_filter)
      {
         const float beta = 0.02f;
         const float eps = 1e-12f;
         const float pi = static_cast<float>(M_PI);
         for (size_t i = 0; i < enhanced.size(); ++i)
         {
            float mask = std::abs(enhanced[i]) / (std::abs(spec[i]) + eps);
            mask = std::min(std::max(mask, eps), 1.f);
            const float mask_sin = mask * std::max(std::sin(pi * mask / 2), eps);
            const float ratio = mask / mask_sin;
            const float pf = (1 + beta) / (1 + beta * ratio * ratio);
            enhanced[i] = { enhanced[i].real() * pf, enhanced[i].imag() * pf };
         }
      }

      return enhanced;
   }
}
