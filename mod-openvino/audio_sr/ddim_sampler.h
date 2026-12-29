#pragma once

#include "audiosr_common.h"

namespace ov_audiosr
{
   class DDPMLatentDiffusion;

   // AudioSR's DDIM sampler (eta 1, v-parameterization, uniform time steps, cosine noise schedule), on plain float buffers.
   class DDIMSampler
   {
   public:

      DDIMSampler(DDPMLatentDiffusion* model);

      // The time steps a run with 'ddim_num_steps' uses (like the original, there can be one more than asked for).
      static size_t step_count(int64_t ddim_num_steps);

      // Starts from noise (drawn from 'rng') and returns the latent ([16][H][32], latent_size values), or an empty vector
      // if the callback cancelled. 'conditioning' has latent_size values; the unconditional one is a constant.
      std::vector<float> sample(int64_t ddim_num_steps,
         const std::vector<float>& conditioning,
         double unconditional_guidance_scale,
         TorchRng& rng,
         size_t latent_size,
         std::optional< CallbackParams > callback_params = {});

   private:

      DDPMLatentDiffusion* _model;

      void _register_schedule();
      void _make_schedule(int64_t ddim_num_steps, double ddim_eta);

      static constexpr int64_t TIMESTEPS = 1000;

      // the model's schedule (float32 like the original's buffers)
      std::vector<float> _alphas_cumprod;
      std::vector<float> _sqrt_alphas_cumprod;
      std::vector<float> _sqrt_one_minus_alphas_cumprod;

      // the schedule of the sampler
      std::vector<int64_t> _ddim_timesteps;
      std::vector<float> _ddim_sigmas;
      std::vector<float> _ddim_alphas_prev;
   };
}
