#pragma once

#include "audiosr_common.h"

namespace ov_audiosr
{
   // The VAE of AudioSR's first stage: the encoder (with quant_conv), and the decoder (with post_quant_conv).
   class AutoEncoder
   {
   public:

      AutoEncoder(std::shared_ptr< AudioSR_Config > config);

      // A sample of the posterior of the log mel spectrogram 'x' ([T][256] values, T = 1024 or 512): mean + std * noise.
      // 'noise' has latent_size() values. Returns latent_size() values, [16][T / 8][32].
      std::vector<float> encode_sample(const float* x, const float* noise);

      // The mel spectrogram ([T][256]) of a latent ([16][T / 8][32], latent_size() values). The tensor belongs to the decoder
      // and is valid until the next call.
      ov::Tensor decode(const float* z);

      size_t latent_size() const { return _latent_size; }

      void set_config(AudioSR_Config config);

   private:

      std::shared_ptr< AudioSR_Config > _config;

      ov::InferRequest _encoder_infer;
      ov::InferRequest _quant_conv_infer;

      ov::InferRequest _post_quant_conv;
      ov::InferRequest _decoder_infer;

      size_t _latent_size = 0;
      int _mel_frames() const;

      void _init_audiosr_encoder();
      void _init_quant_conv();
      void _init_post_quant_conv();
      void _init_audiosr_decoder();
   };
}
