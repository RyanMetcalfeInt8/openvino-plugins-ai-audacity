#include "autoencoder.h"
#include "utils/perf_log.h"
#include <algorithm>
#include <cmath>
#include <cstring>

#define MODEL_FILE_EXT ".xml"

namespace ov_audiosr
{

   int AutoEncoder::_mel_frames() const
   {
      return _config->chunk_size == AudioSRModelChunkSize::FIVE_SEC ? 512 : 1024;
   }

   void AutoEncoder::_init_audiosr_encoder()
   {
      ov_perf::LoadScope load_scope(std::string("AudioSR VAE encoder [") + _config->first_stage_encoder_device + "]");
      auto& core = _config->core;

      auto modelpath = FullPath(_config->model_folder, "audiosr_encoder" MODEL_FILE_EXT);
      std::shared_ptr<ov::Model> model = core.read_model(modelpath);

      // Always reshaped (also for the 10.24 s chunk): the IRs of the current export have a dynamic time axis, the old ones
      // a fixed 10.24 s one (where the 10.24 s reshape is a no-op).
      model->reshape({ 1,1,_mel_frames(),256 });

      auto compiledModel = core.compile_model(model, _config->first_stage_encoder_device);
      _encoder_infer = compiledModel.create_infer_request();
   }

   void AutoEncoder::_init_quant_conv()
   {
      ov_perf::LoadScope load_scope(std::string("AudioSR quant_conv [") + _config->first_stage_encoder_device + "]");
      auto& core = _config->core;

      auto modelpath = FullPath(_config->model_folder, "quant_conv" MODEL_FILE_EXT);
      std::shared_ptr<ov::Model> model = core.read_model(modelpath);

      model->reshape({ 1,32,_mel_frames() / 8,32 });

      auto compiledModel = core.compile_model(model, _config->first_stage_encoder_device);
      _quant_conv_infer = compiledModel.create_infer_request();

      //link encoder infer to quant conv 
      _quant_conv_infer.set_tensor("h", _encoder_infer.get_tensor("h"));
   }

   void AutoEncoder::_init_post_quant_conv()
   {
      ov_perf::LoadScope load_scope(std::string("AudioSR post_quant_conv [") + _config->first_stage_encoder_device + "]");
      auto& core = _config->core;

      auto modelpath = FullPath(_config->model_folder, "post_quant_conv" MODEL_FILE_EXT);
      std::shared_ptr<ov::Model> model = core.read_model(modelpath);

      model->reshape({ 1,16,_mel_frames() / 8,32 });

      auto compiledModel = core.compile_model(model, _config->first_stage_encoder_device);
      _post_quant_conv = compiledModel.create_infer_request();
   }

   void AutoEncoder::_init_audiosr_decoder()
   {
      ov_perf::LoadScope load_scope(std::string("AudioSR VAE decoder [") + _config->first_stage_encoder_device + "]");
      auto& core = _config->core;

      auto modelpath = FullPath(_config->model_folder, "audiosr_decoder" MODEL_FILE_EXT);

      std::shared_ptr<ov::Model> model = core.read_model(modelpath);

      std::map<ov::Output<ov::Node>, ov::PartialShape> port_to_shape;
      port_to_shape[model->input("z")] = { 1,16,_mel_frames() / 8,32 };
      model->reshape(port_to_shape);

      auto compiledModel = core.compile_model(model, _config->first_stage_encoder_device);
      _decoder_infer = compiledModel.create_infer_request();

      //link encoder infer to quant conv 
      _decoder_infer.set_input_tensor(_post_quant_conv.get_output_tensor());
   }

   AutoEncoder::AutoEncoder(std::shared_ptr< AudioSR_Config > config)
      : _config(config)
   {
      if (!_config)
         throw std::runtime_error("AutoEncoder: config is null!");

      _init_audiosr_encoder();
      _init_quant_conv();
      _init_post_quant_conv();
      _init_audiosr_decoder();
      _latent_size = _post_quant_conv.get_input_tensor().get_size();
   }



   void AutoEncoder::set_config(AudioSR_Config config)
   {
      if (!_config)
         throw std::runtime_error("AutoEncoder::set_config: config is null!");

      if (config.first_stage_encoder_device != _config->first_stage_encoder_device)
      {
         _config->first_stage_encoder_device = config.first_stage_encoder_device;

         _init_audiosr_encoder();
         _init_quant_conv();
         _init_post_quant_conv();
         _init_audiosr_decoder();
      }
   }


   std::vector<float> AutoEncoder::encode_sample(const float* x, const float* noise)
   {
      //run encoder
      ov::Tensor input = _encoder_infer.get_tensor("x");
      std::memcpy(input.data<float>(), x, input.get_byte_size());
      _encoder_infer.infer();

      //run quant_conv
      _quant_conv_infer.infer();

      // moments: [1, 32, T / 8, 32], the mean in the first 16 channels, the log of the variance in the other 16
      const ov::Tensor moments = _quant_conv_infer.get_tensor("moments");
      if (moments.get_size() != 2 * _latent_size)
      {
         throw std::runtime_error("AutoEncoder: unexpected size of the encoder's output");
      }
      const float* mean = moments.data<float>();
      const float* logvar = mean + _latent_size;

      // DiagonalGaussianDistribution.sample: mean + std * noise, std = exp(0.5 * clamp(logvar, -30, 20))
      std::vector<float> sample(_latent_size);
      for (size_t i = 0; i < _latent_size; ++i)
      {
         const float lv = std::min(std::max(logvar[i], -30.f), 20.f);
         sample[i] = mean[i] + std::exp(0.5f * lv) * noise[i];
      }
      return sample;
   }

   ov::Tensor AutoEncoder::decode(const float* z)
   {
      ov::Tensor input = _post_quant_conv.get_input_tensor();
      std::memcpy(input.data<float>(), z, input.get_byte_size());

      //run post-quant
      _post_quant_conv.infer();

      //run decode
      _decoder_infer.infer();

      return _decoder_infer.get_output_tensor();
   }

}
