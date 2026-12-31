#pragma once

#include "audiosr_common.h"

namespace ov_audiosr
{
   class AutoEncoder;
   class DDIMSampler;
   class DDPMLatentDiffusion
   {
   public:

      DDPMLatentDiffusion(std::shared_ptr< AudioSR_Config > config);
      ~DDPMLatentDiffusion();

      // One run of the diffusion model: x_noisy and cond are [16][H][32] (latent_size values), so is the result.
      void apply_model(const float* x_noisy, int64_t t, const float* cond, float* out);

      void set_config(AudioSR_Config config);

      // What the stages hand on to each other.
      struct DDPMLatentDiffusionIntermediate
      {
         TorchRng rng;                // the random numbers go on where the previous stage left them
         std::vector<float> c;        // stage 1: the conditioning, a sample of the encoded lowpass mel spectrogram
         std::vector<float> samples;  // stage 2: the latent the diffusion made
      };

      // The conditioning: the VAE encoding of the lowpass mel spectrogram, sampled with the first random numbers of the seed
      // (as in the original, whose generator draws them for the (unused) latent of the input and for this).
      std::shared_ptr< DDPMLatentDiffusionIntermediate > generate_batch_stage1(const Batch& batch, int64_t seed = 42);

      // The diffusion. Returns {} if cancelled (callback_params).
      std::shared_ptr< DDPMLatentDiffusionIntermediate > generate_batch_stage2(std::shared_ptr< DDPMLatentDiffusionIntermediate > intermediate,
         int64_t ddim_steps = 50, double unconditional_guidance_scale = 3.5,
         std::optional< CallbackParams > callback_params = {});

      // Decoder, vocoder and postprocessing. Returns the waveform (16 samples longer than the batch's).
      std::vector<float> generate_batch_stage3(std::shared_ptr< DDPMLatentDiffusionIntermediate > intermediate,
         const Batch& batch);

      AudioSRModelChunkSize get_chunk_size()
      {
         if (_config)
         {
            return _config->chunk_size;
         }

         throw std::runtime_error("get_chunk_size: _config unexpectedly not set.");
      }


   private:

      std::shared_ptr< AudioSR_Config > _config;

      std::shared_ptr< AutoEncoder > _first_stage_encoder;

      ov::InferRequest _ddpm_infer;
      ov::InferRequest _vocoder_infer;
      size_t _vocoder_frames = 0; // the mel frames that the vocoder is compiled for (a window of the chunk, or all of it)

      std::shared_ptr< DDIMSampler > _sampler;

      // LatentDiffusion's scale_factor; the same in the basic and the speech checkpoint (0.3342)
      float _scale_factor = 0.334240138530731201f;

      void _init_ddpm();
      void _init_vocoder();
   };
}
