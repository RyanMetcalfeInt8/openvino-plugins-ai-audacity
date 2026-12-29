#include "ddim_sampler.h"
#include "ddpm_latent_diffusion.h"

#include <cmath>

namespace ov_audiosr
{

   DDIMSampler::DDIMSampler(DDPMLatentDiffusion* model)
      : _model(model)
   {
      _register_schedule();
   }

   // In the python version, this is found within the DDPM class: the "cosine" beta schedule of the model
   // (timesteps = 1000, cosine_s = 0.008), in double precision and kept as float32.
   void DDIMSampler::_register_schedule()
   {
      const double cosine_s = 0.008;
      const double pi = 3.14159265358979323846;

      std::vector<double> alphas(TIMESTEPS + 1);
      for (int64_t i = 0; i <= TIMESTEPS; ++i)
      {
         const double t = static_cast<double>(i) / static_cast<double>(TIMESTEPS) + cosine_s;
         const double c = std::cos(t / (1 + cosine_s) * pi / 2);
         alphas[static_cast<size_t>(i)] = c * c;
      }
      for (int64_t i = TIMESTEPS; i >= 0; --i)
      {
         alphas[static_cast<size_t>(i)] /= alphas[0];
      }

      _alphas_cumprod.resize(TIMESTEPS);
      _sqrt_alphas_cumprod.resize(TIMESTEPS);
      _sqrt_one_minus_alphas_cumprod.resize(TIMESTEPS);
      double cumulative = 1.0;
      for (size_t i = 0; i < static_cast<size_t>(TIMESTEPS); ++i)
      {
         const double beta = 1 - alphas[i + 1] / alphas[i];
         cumulative *= 1.0 - beta;
         _alphas_cumprod[i] = static_cast<float>(cumulative);
         _sqrt_alphas_cumprod[i] = static_cast<float>(std::sqrt(cumulative));
         _sqrt_one_minus_alphas_cumprod[i] = static_cast<float>(std::sqrt(1.0 - cumulative));
      }
   }

   static std::vector<int64_t> make_ddim_timesteps(int64_t num_ddim_timesteps, int64_t num_ddpm_timesteps)
   {
      // "uniform": every c-th step, +1 to get the final alpha values right
      const int64_t c = std::max<int64_t>(1, num_ddpm_timesteps / std::max<int64_t>(1, num_ddim_timesteps));
      std::vector<int64_t> steps;
      for (int64_t i = 0; i < num_ddpm_timesteps; i += c)
      {
         steps.push_back(i + 1);
      }
      return steps;
   }

   size_t DDIMSampler::step_count(int64_t ddim_num_steps)
   {
      return make_ddim_timesteps(ddim_num_steps, TIMESTEPS).size();
   }

   void DDIMSampler::_make_schedule(int64_t ddim_num_steps, double ddim_eta)
   {
      _ddim_timesteps = make_ddim_timesteps(ddim_num_steps, TIMESTEPS);

      // make_ddim_sampling_parameters: the alphas are the (float32) cumulative products at the time steps
      const size_t n = _ddim_timesteps.size();
      _ddim_sigmas.resize(n);
      _ddim_alphas_prev.resize(n);
      for (size_t i = 0; i < n; ++i)
      {
         const double alpha = _alphas_cumprod[static_cast<size_t>(_ddim_timesteps[i])];
         const double alpha_prev = (i == 0) ? _alphas_cumprod[0] : _alphas_cumprod[static_cast<size_t>(_ddim_timesteps[i - 1])];
         _ddim_alphas_prev[i] = static_cast<float>(alpha_prev);
         _ddim_sigmas[i] = static_cast<float>(ddim_eta * std::sqrt((1 - alpha_prev) / (1 - alpha) * (1 - alpha / alpha_prev)));
      }
   }

   std::vector<float> DDIMSampler::sample(int64_t ddim_num_steps,
      const std::vector<float>& conditioning,
      double unconditional_guidance_scale,
      TorchRng& rng,
      size_t latent_size,
      std::optional< CallbackParams > callback_params)
   {
      _make_schedule(ddim_num_steps, 1.0);

      // the unconditional conditioning (in the python version made by VAEFeatureExtract: -11.4981 + embed * 0)
      const bool guided = unconditional_guidance_scale != 1.0;
      std::vector<float> unconditional;
      if (guided)
      {
         unconditional.assign(latent_size, -11.4981f);
      }

      std::vector<float> img(latent_size);
      rng.randn(img.data(), latent_size);

      std::vector<float> model_output(latent_size), model_uncond, noise(latent_size);
      const size_t total_steps = _ddim_timesteps.size();

      for (size_t i = 0; i < total_steps; i++)
      {
         const size_t index = total_steps - i - 1;
         const int64_t t = _ddim_timesteps[index];

         _model->apply_model(img.data(), t, conditioning.data(), model_output.data());
         if (guided)
         {
            model_uncond.resize(latent_size);
            _model->apply_model(img.data(), t, unconditional.data(), model_uncond.data());
         }

         const float scale = static_cast<float>(unconditional_guidance_scale);
         const float a_prev = _ddim_alphas_prev[index];
         const float sigma_t = _ddim_sigmas[index];
         const float sqrt_alpha = _sqrt_alphas_cumprod[static_cast<size_t>(t)];
         const float sqrt_one_minus_alpha = _sqrt_one_minus_alphas_cumprod[static_cast<size_t>(t)];
         const float sqrt_a_prev = std::sqrt(a_prev);
         const float dir_scale = std::sqrt(1.0f - a_prev - sigma_t * sigma_t);

         // the noise of this step (drawn even if the sigma is 0, as the original does)
         rng.randn(noise.data(), latent_size);

         for (size_t k = 0; k < latent_size; ++k)
         {
            float v = model_output[k];
            if (guided)
            {
               v = model_uncond[k] + scale * (v - model_uncond[k]);
            }
            const float x = img[k];
            const float e_t = sqrt_alpha * v + sqrt_one_minus_alpha * x;      // _predict_eps_from_z_and_v
            const float pred_x0 = sqrt_alpha * x - sqrt_one_minus_alpha * v;  // _predict_start_from_z_and_v
            const float dir_xt = dir_scale * e_t;
            img[k] = sqrt_a_prev * pred_x0 + dir_xt + sigma_t * noise[k];     // temperature 1
         }

         if (callback_params && callback_params->callback)
         {
            if (!callback_params->callback(static_cast<int>(i), callback_params->user))
            {
               //if cancelled, return an empty result
               return {};
            }
         }
      }

      return img;
   }
}
