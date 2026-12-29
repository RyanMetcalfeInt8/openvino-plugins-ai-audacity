#pragma once
#include <memory>
#include <vector>
#include "audiosr_common.h"

namespace ov_audiosr
{
   class DDPMLatentDiffusion;
   class AudioSR
   {
   public:

      // first_stage_encoder_device: the VAE (encoder, quant_conv, post_quant_conv, decoder); ddpm__device: the diffusion
      // model; vocoder_device: the vocoder.
      AudioSR(std::string model_folder,
         std::string first_stage_encoder_device,
         std::string ddpm__device,
         std::string vocoder_device,
         AudioSRModel model_selection,
         AudioSRModelChunkSize chunk_size,
         std::string cache_dir = "");

      // Prepares a chunk (at most nchunk_samples() samples of 48 kHz audio) for the models, as AudioSR does: the mean is
      // removed and the peak set to 0.5; the chunk is zero padded to nchunk_samples(); the spectrum's cutoff is looked for,
      // the signal lowpass filtered there, and the mel spectrogram of the result computed.
      Batch normalize_and_pad(const float* pSamples, size_t num_samples);

      // Runs the three stages one after the other. Returns {} if cancelled (callback_params).
      std::vector<float> run_audio_sr(const Batch& batch,
         double unconditional_guidance_scale = 3.5,
         int ddim_steps = 50,
         int64_t seed = 42,
         std::optional< CallbackParams > callback_params = {}
      );

      struct AudioSRIntermediate;
      std::shared_ptr< AudioSRIntermediate > run_audio_sr_stage1(const Batch& batch,
         int64_t seed = 42);

      // Note: This will return {} if user cancels (via callback_params)
      std::shared_ptr< AudioSRIntermediate > run_audio_sr_stage2(std::shared_ptr< AudioSRIntermediate > intermediate,
         double unconditional_guidance_scale = 3.5,
         int ddim_steps = 50,
         int64_t seed = 42,
         std::optional< CallbackParams > callback_params = {});

      // The waveform: 16 samples more than nchunk_samples().
      std::vector<float> run_audio_sr_stage3(std::shared_ptr< AudioSRIntermediate > intermediate, const Batch& batch);

      // How many time steps (and callbacks) stage 2 makes for ddim_steps.
      static size_t step_count(int ddim_steps);

      // How many samples we apply super res pipeline to at once.
      // Will return 491520 (10.24 seconds @ 48 khz) if AudioSRModelChunkSize=TEN_SECONDS
      // Will return 245760 (5.12 seconds @ 48 khz) if AudioSRModelChunkSize=FIVE_SECONDS
      const size_t nchunk_samples() { return _nchunk_samples; };

      AudioSR_Config config()
      {
         if (_audio_sr_config)
         {
            return *_audio_sr_config;
         }

         throw std::runtime_error("config not set.");
      }

      void set_config(AudioSR_Config config);

   private:

      // The log mel spectrogram of 'waveform' (n samples), [target_frame][256]: AudioSR's wav_feature_extraction. Optionally
      // also the sum over time of the magnitude of each of the 1024 frequency bins.
      std::vector<float> _mel_features(const float* waveform, size_t n, int64_t target_frame, std::vector<double>* bin_energy, bool want_mel);

      std::vector<float> _mel_basis; // [256][1025], what librosa's mel filter bank makes for the settings of AudioSR

      std::shared_ptr< AudioSR_Config > _audio_sr_config;
      std::shared_ptr< DDPMLatentDiffusion > _ddpm_latent_diffusion;

      size_t _nchunk_samples = 491520;

   };
}
