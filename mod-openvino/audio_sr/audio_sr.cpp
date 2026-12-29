
#include "audio_sr.h"
#include "ddpm_latent_diffusion.h"
#include "ddim_sampler.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>

#include <dsp/iir.h>
#include <dsp/stft.h>

namespace ov_audiosr
{
   namespace
   {
      constexpr size_t MEL_BINS = 256;
      constexpr size_t STFT_BINS = 1025;       // n_fft / 2 + 1; the model's features keep the lowest 1024
      constexpr size_t FILTER_LENGTH = 2048;
      constexpr size_t HOP_LENGTH = 480;
      constexpr size_t MEL_PADDING = (FILTER_LENGTH - HOP_LENGTH) / 2;
      constexpr double SAMPLING_RATE = 48000.0;
      constexpr int LOWPASS_ORDER = 8;

      std::vector<float> read_floats(const std::string& filename, size_t count)
      {
#ifdef WIN32
         std::ifstream rf(ToWString(filename), std::ios::binary);
#else
         std::ifstream rf(filename, std::ios::binary);
#endif
         if (!rf.is_open())
         {
            throw std::runtime_error("Unable to open: " + filename);
         }
         std::vector<float> data(count);
         rf.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(float)));
         if (static_cast<size_t>(rf.gcount()) != count * sizeof(float))
         {
            throw std::runtime_error("Unexpected size of: " + filename);
         }
         return data;
      }
   }

   AudioSR::AudioSR(std::string model_folder,
      std::string first_stage_encoder_device,
      std::string ddpm__device,
      std::string vocoder_device,
      AudioSRModel model_selection,
      AudioSRModelChunkSize chunk_size,
      std::string cache_dir)
   {
      //The python version calculates this as:
      // from librosa.filters import mel as librosa_mel_fn
      // sampling_rate = 48000;
      // filter_length = 2048;
      // n_mel = 256;
      // mel_fmin = 20;
      // mel_fmax = 24000;
      // mel = librosa_mel_fn(sr=sampling_rate, n_fft=filter_length, n_mels=n_mel, fmin=mel_fmin, fmax=mel_fmax)
      // Since this is a constant, rather than porting all of the librosa logic needed to compute it, we dumped
      // it to disk as 'mel_24000_cpu.raw', and read it back in here.
      _mel_basis = read_floats(FullPath(model_folder, "mel_24000_cpu.raw"), MEL_BINS * STFT_BINS);

      _audio_sr_config = std::make_shared< AudioSR_Config >();
      _audio_sr_config->model_folder = model_folder;
      _audio_sr_config->first_stage_encoder_device = first_stage_encoder_device;
      _audio_sr_config->ddpm__device = ddpm__device;
      _audio_sr_config->vocoder_device = vocoder_device;
      _audio_sr_config->model_selection = model_selection;
      _audio_sr_config->chunk_size = chunk_size;

      if (!cache_dir.empty())
      {
         _audio_sr_config->core.set_property(ov::cache_dir(cache_dir));
      }

      switch (chunk_size)
      {
         case AudioSRModelChunkSize::TEN_SEC:
            _nchunk_samples = 491520; //10.24 * 48000
         break;

         case AudioSRModelChunkSize::FIVE_SEC:
            _nchunk_samples = 245760; //5.12 * 48000
         break;

         default:
            throw std::runtime_error("Invalid AudioSRModelChunkSize");
            break;
      }

      _ddpm_latent_diffusion = std::make_shared< DDPMLatentDiffusion >(_audio_sr_config);
   }

   void AudioSR::set_config(AudioSR_Config config)
   {
      _ddpm_latent_diffusion->set_config(config);
   }

   size_t AudioSR::step_count(int ddim_steps)
   {
      return DDIMSampler::step_count(ddim_steps);
   }

   // mel_spectrogram_train + wav_feature_extraction of AudioSR: reflect padding, an STFT without centering (n_fft 2048,
   // hop 480, Hann), the magnitudes through the mel filter bank, log(max(x, 1e-5)). The frames are cut or zero padded to
   // target_frame, and transposed to [frame][mel bin].
   std::vector<float> AudioSR::_mel_features(const float* waveform, size_t n, int64_t target_frame, std::vector<double>* bin_energy,
      bool want_mel)
   {
      std::vector<float> padded(n + 2 * MEL_PADDING);
      std::copy(waveform, waveform + n, padded.begin() + MEL_PADDING);
      for (size_t i = 0; i < MEL_PADDING; ++i)
      {
         padded[i] = waveform[MEL_PADDING - i];
         padded[MEL_PADDING + n + i] = waveform[n - 2 - i];
      }

      ov_dsp::Stft stft(FILTER_LENGTH, HOP_LENGTH, ov_dsp::hann_window(FILTER_LENGTH), false, ov_dsp::default_threads(), false);
      const size_t frames = stft.frames_for(padded.size());
      std::vector<std::complex<float>> spec(STFT_BINS * frames);
      stft.forward(padded.data(), 1, padded.size(), padded.size(), spec.data(), STFT_BINS * frames);

      const size_t used = std::min<size_t>(frames, static_cast<size_t>(target_frame));

      // magnitudes, [bin][frame]
      std::vector<float> magnitude(STFT_BINS * used);
      for (size_t k = 0; k < STFT_BINS; ++k)
      {
         for (size_t t = 0; t < used; ++t)
         {
            magnitude[k * used + t] = std::abs(spec[k * frames + t]);
         }
      }

      if (bin_energy)
      {
         bin_energy->assign(STFT_BINS - 1, 0.0); // the odd last bin is dropped (pad_spec)
         for (size_t k = 0; k + 1 < STFT_BINS; ++k)
         {
            double sum = 0.0;
            for (size_t t = 0; t < used; ++t)
            {
               sum += magnitude[k * used + t];
            }
            (*bin_energy)[k] = sum;
         }
      }

      std::vector<float> mel;
      if (want_mel)
      {
         mel.assign(static_cast<size_t>(target_frame) * MEL_BINS, 0.f);
         for (size_t m = 0; m < MEL_BINS; ++m)
         {
            const float* weights = _mel_basis.data() + m * STFT_BINS;
            size_t first = 0, last = STFT_BINS;
            while (first < last && weights[first] == 0.f) ++first;
            while (last > first && weights[last - 1] == 0.f) --last;
            for (size_t t = 0; t < used; ++t)
            {
               float sum = 0.f;
               for (size_t k = first; k < last; ++k)
               {
                  sum += weights[k] * magnitude[k * used + t];
               }
               mel[t * MEL_BINS + m] = std::log(std::max(sum, 1e-5f));
            }
         }
      }
      return mel;
   }

   Batch AudioSR::normalize_and_pad(const float* pSamples, size_t num_samples)
   {
      if (!pSamples)
      {
         throw std::runtime_error("pSamples is NULL");
      }

      if (num_samples == 0 || num_samples > nchunk_samples())
      {
         throw std::runtime_error("num_samples must be > 0 and <= nchunk_samples");
      }

      //normalize it: remove the mean, set the peak to 0.5, and zero pad to the chunk size.
      std::vector<float> waveform(nchunk_samples(), 0.f);
      {
         double sum = 0.0;
         for (size_t i = 0; i < num_samples; ++i)
         {
            sum += pSamples[i];
         }
         const float mean = static_cast<float>(sum / static_cast<double>(num_samples));
         float peak = 0.f;
         for (size_t i = 0; i < num_samples; ++i)
         {
            waveform[i] = pSamples[i] - mean;
            peak = std::max(peak, std::abs(waveform[i]));
         }
         const float divisor = peak + 1e-8f;
         for (size_t i = 0; i < num_samples; ++i)
         {
            waveform[i] = waveform[i] / divisor * 0.5f;
         }
      }

      Batch batch;
      batch.target_frame = static_cast<int64_t>(nchunk_samples() / HOP_LENGTH); // 100 frames per second

      // the spectrum's cutoff: where the cumulative energy over frequency (of the magnitude summed over time) reaches
      // 98.5 % (_locate_cutoff_freq)
      std::vector<double> energy;
      _mel_features(waveform.data(), waveform.size(), batch.target_frame, &energy, false);
      for (size_t k = 1; k < energy.size(); ++k)
      {
         energy[k] += energy[k - 1];
      }
      batch.cutoff_freq = (static_cast<double>(find_cutoff(energy, 0.985)) / 1024.0) * 24000.0;

      // If the audio is almost empty. Give up processing
      if (batch.cutoff_freq < 1000.0)
         batch.cutoff_freq = 24000.0;

      // the lowpass filtered signal that the models are conditioned on
      {
         const std::vector<double> input(waveform.begin(), waveform.end());
         const auto filtered = ov_dsp::audiosr_lowpass(input, static_cast<int64_t>(batch.cutoff_freq), SAMPLING_RATE, LOWPASS_ORDER);
         batch.waveform_lowpass.assign(filtered.begin(), filtered.end());
         batch.waveform_lowpass.resize(waveform.size(), 0.f);
      }

      batch.lowpass_mel = _mel_features(batch.waveform_lowpass.data(), batch.waveform_lowpass.size(), batch.target_frame, nullptr, true);
      return batch;
   }


   std::vector<float> AudioSR::run_audio_sr(const Batch& batch,
      double unconditional_guidance_scale,
      int ddim_steps,
      int64_t seed,
      std::optional< CallbackParams > callback_params
   )
   {
      auto intermediate = run_audio_sr_stage1(batch, seed);

      intermediate = run_audio_sr_stage2(intermediate, unconditional_guidance_scale, ddim_steps, seed, callback_params);
      if (!intermediate)
      {
         return {};
      }

      return run_audio_sr_stage3(intermediate, batch);
   }

   struct AudioSR::AudioSRIntermediate
   {
      std::shared_ptr< DDPMLatentDiffusion::DDPMLatentDiffusionIntermediate > intermediate;
   };

   std::shared_ptr< AudioSR::AudioSRIntermediate > AudioSR::run_audio_sr_stage1(const Batch& batch, int64_t seed)
   {
      auto intermediate = std::make_shared< AudioSR::AudioSRIntermediate >();

      intermediate->intermediate = _ddpm_latent_diffusion->generate_batch_stage1(batch, seed);

      return intermediate;
   }

   std::shared_ptr< AudioSR::AudioSRIntermediate > AudioSR::run_audio_sr_stage2(std::shared_ptr< AudioSR::AudioSRIntermediate > intermediate,
      double unconditional_guidance_scale,
      int ddim_steps,
      int64_t /*seed: used by stage 1; the random numbers go on from there*/,
      std::optional< CallbackParams > callback_params)
   {
      if (!intermediate)
      {
         throw std::runtime_error("AudioSR::run_audio_sr_stage2: intermediate is null!");
      }

      if (!intermediate->intermediate)
      {
         throw std::runtime_error("AudioSR::run_audio_sr_stage2: latent diffusion intermediate is null!");
      }

      intermediate->intermediate = _ddpm_latent_diffusion->generate_batch_stage2(intermediate->intermediate,
         ddim_steps, unconditional_guidance_scale, callback_params);

      // this can happen if user cancelled..
      if (!intermediate->intermediate)
         return {};

      return intermediate;
   }

   std::vector<float> AudioSR::run_audio_sr_stage3(std::shared_ptr< AudioSR::AudioSRIntermediate > intermediate, const Batch& batch)
   {
      if (!intermediate)
      {
         throw std::runtime_error("AudioSR::run_audio_sr_stage3: intermediate is null!");
      }

      if (!intermediate->intermediate)
      {
         throw std::runtime_error("AudioSR::run_audio_sr_stage3: latent diffusion intermediate is null!");
      }

      return _ddpm_latent_diffusion->generate_batch_stage3(intermediate->intermediate, batch);
   }

}
