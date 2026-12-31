#include "ddpm_latent_diffusion.h"
#include "utils/perf_log.h"
#include "autoencoder.h"
#include "ddim_sampler.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <exception>
#include <cstring>
#include <map>

#include <dsp/stft.h>

namespace ov_audiosr
{
   namespace
   {
      constexpr size_t MEL_BINS = 256;

      // postprocessing's STFT: librosa.stft's defaults for n_fft 2048 (hop 512, Hann, zero padded)
      constexpr size_t PP_N_FFT = 2048;
      constexpr size_t PP_HOP = 512;

      // The vocoder is compiled for a window of this many mel frames, not for the whole chunk, and run over the chunk in
      // overlapping windows: its output depends only on the nearby frames (a receptive field of ~21 frames), so with
      // VOCODER_CONTEXT frames of context on each side that are dropped, the result is the same as that of one run over the
      // whole chunk (bit-identical on the CPU), while the compile time on the NPU grows with the length of the input (about
      // 24 s + 0.6 s per frame: 620 s for 1024 frames, 100 s for 128).
      // OPENVINO_AI_VOCODER_WINDOW=<frames> overrides the window (0: one run over the whole chunk).
      constexpr size_t VOCODER_WINDOW = 128;
      constexpr size_t VOCODER_CONTEXT = 24;
      // The vocoder's output has 16 samples more than its input has frames * hop (8 on each side).
      constexpr size_t VOCODER_EDGE = 8;

      size_t vocoder_window_frames(size_t chunk_frames)
      {
         size_t window = VOCODER_WINDOW;
         if (const char* value = std::getenv("OPENVINO_AI_VOCODER_WINDOW"))
         {
            window = static_cast<size_t>(std::strtoul(value, nullptr, 10));
         }
         // a window that has no room for a core, or that is not shorter than the chunk: one run
         if (window <= 2 * VOCODER_CONTEXT || window >= chunk_frames)
         {
            return chunk_frames;
         }
         return window;
      }
   }

   void DDPMLatentDiffusion::_init_ddpm()
   {
      ov_perf::LoadScope load_scope(std::string("AudioSR diffusion model [") + _config->ddpm__device + "]");
      auto& core = _config->core;

      std::string subfolder = _config->model_selection == AudioSRModel::BASIC ? "basic" : "speech";
      auto model_folder = FullPath(_config->model_folder, subfolder);

      auto xml_name = FullPath(model_folder, "ddpm.xml");
      std::shared_ptr<ov::Model> model = core.read_model(xml_name);

      // Always reshaped (also for the 10.24 s chunk): the IRs of the current export have a dynamic time axis, the old ones
      // a fixed 10.24 s one (where the 10.24 s reshape is a no-op).
      const int latent_frames = _config->chunk_size == AudioSRModelChunkSize::FIVE_SEC ? 64 : 128;
      std::map<ov::Output<ov::Node>, ov::PartialShape> port_to_shape;
      port_to_shape[model->input("x_noisy")] = { 1,16,latent_frames,32 };
      port_to_shape[model->input("t")] = { 1 };
      port_to_shape[model->input("cond")] = { 1,16,latent_frames,32 };
      model->reshape(port_to_shape);

      auto compiledModel = core.compile_model(model, _config->ddpm__device);
      _ddpm_infer = compiledModel.create_infer_request();
   }

   void DDPMLatentDiffusion::_init_vocoder()
   {
      ov_perf::LoadScope load_scope(std::string("AudioSR vocoder [") + _config->vocoder_device + "]");
      auto& core = _config->core;

      auto modelpath = FullPath(_config->model_folder, "vocoder.xml");
      std::shared_ptr<ov::Model> model = core.read_model(modelpath);

      const size_t chunk_frames = _config->chunk_size == AudioSRModelChunkSize::FIVE_SEC ? 512 : 1024;
      _vocoder_frames = vocoder_window_frames(chunk_frames);
      model->reshape({ 1, 256, static_cast<int64_t>(_vocoder_frames) });

      ov::CompiledModel compiledModel;
      if (_config->vocoder_device.rfind("NPU", 0) == 0 && !std::getenv("OPENVINO_AI_NPU_NO_NPUW"))
      {
         // On the NPU the vocoder goes through NPUW (the NPU plugin's wrapper), which splits it into subgraphs and compiles them
         // in parallel: 100 s -> 45 s for the window (measured with OpenVINO 2026.5.1; NPUW's folding of repeated blocks gains
         // nothing here). The option is marked unstable in OpenVINO, so if this compile fails, compile the plain way.
         try
         {
            compiledModel = core.compile_model(model, _config->vocoder_device,
               ov::AnyMap{ {"NPU_USE_NPUW", "YES"}, {"NPUW_DEVICES", "NPU"}, {"NPUW_PARALLEL_COMPILE", "YES"} });
         }
         catch (const std::exception&)
         {
            compiledModel = ov::CompiledModel();
         }
      }
      if (!compiledModel)
      {
         compiledModel = core.compile_model(model, _config->vocoder_device);
      }
      _vocoder_infer = compiledModel.create_infer_request();
   }


   DDPMLatentDiffusion::DDPMLatentDiffusion(std::shared_ptr< AudioSR_Config > config)
      : _config(config)
   {
      if (!_config)
         throw std::runtime_error("DDPMLatentDiffusion: config is null!");

      _first_stage_encoder = std::make_shared< AutoEncoder >(config);
      _sampler = std::make_shared< DDIMSampler >(this);
      _init_ddpm();
      _init_vocoder();
   }

   DDPMLatentDiffusion::~DDPMLatentDiffusion() = default;

   void DDPMLatentDiffusion::set_config(AudioSR_Config config)
   {
      if (!_config)
         throw std::runtime_error("DDPMLatentDiffusion::set_config: config is null!");

      _first_stage_encoder->set_config(config);

      if (_config->ddpm__device != config.ddpm__device ||
         _config->model_selection != config.model_selection)
      {
         _config->ddpm__device = config.ddpm__device;
         _config->model_selection = config.model_selection;
         _init_ddpm();
      }

      if (_config->vocoder_device != config.vocoder_device)
      {
         _config->vocoder_device = config.vocoder_device;
         _init_vocoder();
      }
   }

   std::shared_ptr< DDPMLatentDiffusion::DDPMLatentDiffusionIntermediate > DDPMLatentDiffusion::generate_batch_stage1(const Batch& batch, int64_t seed)
   {
      auto intermediate = std::make_shared< DDPMLatentDiffusionIntermediate >();
      intermediate->rng = TorchRng(static_cast<uint64_t>(seed));

      const size_t latent_size = _first_stage_encoder->latent_size();
      if (batch.lowpass_mel.size() != static_cast<size_t>(batch.target_frame) * MEL_BINS)
      {
         throw std::runtime_error("generate_batch_stage1: unexpected size of the lowpass mel spectrogram");
      }

      // The original draws the noise for the (unused) latent of the input first, and then this one from a generator of the
      // same seed (the freshly seeded global one): the same numbers. Only the first draw of ours is this noise.
      std::vector<float> noise(latent_size);
      intermediate->rng.randn(noise.data(), latent_size);

      // c = VAEFeatureExtract(lowpass_mel): the VAE encoder (the same weights as the first stage's) and a sample
      intermediate->c = _first_stage_encoder->encode_sample(batch.lowpass_mel.data(), noise.data());

      return intermediate;
   }

   std::shared_ptr< DDPMLatentDiffusion::DDPMLatentDiffusionIntermediate > DDPMLatentDiffusion::generate_batch_stage2(
      std::shared_ptr< DDPMLatentDiffusion::DDPMLatentDiffusionIntermediate > intermediate,
      int64_t ddim_steps, double unconditional_guidance_scale,
      std::optional< CallbackParams > callback_params)
   {
      if (!intermediate)
      {
         throw std::runtime_error("generate_batch_stage2: intermediate is null.");
      }

      if (intermediate->c.empty())
      {
         throw std::runtime_error("generate_batch_stage2: C is not defined. make sure stage 1 was run.");
      }

      intermediate->samples = _sampler->sample(ddim_steps, intermediate->c, unconditional_guidance_scale, intermediate->rng,
         _first_stage_encoder->latent_size(), callback_params);

      // this can happen if user cancelled..
      if (intermediate->samples.empty())
      {
         return {};
      }

      return intermediate;
   }

   void DDPMLatentDiffusion::apply_model(const float* x_noisy, int64_t t, const float* cond, float* out)
   {
      ov::Tensor x_noisy_ov = _ddpm_infer.get_tensor("x_noisy");
      ov::Tensor cond_ov = _ddpm_infer.get_tensor("cond");
      std::memcpy(x_noisy_ov.data<float>(), x_noisy, x_noisy_ov.get_byte_size());
      std::memcpy(cond_ov.data<float>(), cond, cond_ov.get_byte_size());
      _ddpm_infer.get_tensor("t").data<int64_t>()[0] = t;

      _ddpm_infer.infer();

      const ov::Tensor x_recon = _ddpm_infer.get_output_tensor();
      std::memcpy(out, x_recon.data<float>(), x_recon.get_byte_size());
   }

   namespace
   {
      // postprocessing(): the low resolution part of the output (up to the cutoff of the input's spectrum, and with the
      // energy of the output there matched to the input's) is replaced with the input's.
      std::vector<float> postprocessing(const std::vector<float>& out, const std::vector<float>& x)
      {
         const size_t length = out.size();
         ov_dsp::Stft stft(PP_N_FFT, PP_HOP, ov_dsp::hann_window(PP_N_FFT), false, ov_dsp::default_threads(), true, true);
         const size_t bins = stft.bins();
         const size_t frames_x = stft.frames_for(x.size());
         const size_t frames_out = stft.frames_for(length);
         if (frames_x != frames_out)
         {
            throw std::runtime_error("postprocessing: the output and the input have different numbers of frames");
         }

         std::vector<std::complex<float>> stft_gt(bins * frames_x), stft_out(bins * frames_out);
         stft.forward(x.data(), 1, x.size(), x.size(), stft_gt.data(), bins * frames_x);
         stft.forward(out.data(), 1, length, length, stft_out.data(), bins * frames_out);

         // _get_cutoff_index_np(x): the energy of the input's spectrum, summed over time and accumulated over frequency
         std::vector<double> energy(bins);
         double accumulated = 0.0;
         for (size_t k = 0; k < bins; ++k)
         {
            double sum = 0.0;
            for (size_t t = 0; t < frames_x; ++t)
            {
               sum += std::abs(stft_gt[k * frames_x + t]);
            }
            accumulated += sum;
            energy[k] = accumulated;
         }
         const size_t cutoff = static_cast<size_t>(find_cutoff(energy, 0.985));

         // energy_ratio, limited to 0.8 .. 1.2
         double energy_gt = 0.0, energy_out = 0.0;
         for (size_t t = 0; t < frames_x; ++t)
         {
            energy_gt += std::abs(stft_gt[cutoff * frames_x + t]);
            energy_out += std::abs(stft_out[cutoff * frames_out + t]);
         }
         const double energy_ratio = std::min(std::max(energy_gt / energy_out, 0.8), 1.2);

         for (size_t k = 0; k < cutoff; ++k)
         {
            for (size_t t = 0; t < frames_out; ++t)
            {
               stft_out[k * frames_out + t] = stft_gt[k * frames_x + t] / static_cast<float>(energy_ratio);
            }
         }

         std::vector<float> renewed(length);
         stft.inverse(stft_out.data(), 1, frames_out, bins * frames_out, length, renewed.data(), length);
         return renewed;
      }
   }

   std::vector<float> DDPMLatentDiffusion::generate_batch_stage3(std::shared_ptr< DDPMLatentDiffusionIntermediate > intermediate,
      const Batch& batch)
   {
      if (!intermediate)
      {
         throw std::runtime_error("generate_batch_stage3: intermediate is null.");
      }

      if (intermediate->samples.empty())
      {
         throw std::runtime_error("generate_batch_stage3: samples is not defined. make sure stage 2 was run.");
      }

      // decode_first_stage: z / scale_factor, through the VAE's decoder: the mel spectrogram [T][256]
      const size_t frames = static_cast<size_t>(batch.target_frame);
      std::vector<float> z(intermediate->samples.size());
      const float inverse_scale = 1.f / _scale_factor;
      for (size_t i = 0; i < z.size(); ++i)
      {
         z[i] = inverse_scale * intermediate->samples[i];
      }
      const ov::Tensor decoded = _first_stage_encoder->decode(z.data());
      if (decoded.get_size() != frames * MEL_BINS)
      {
         throw std::runtime_error("generate_batch_stage3: unexpected size of the decoded mel spectrogram");
      }
      std::vector<float> mel(decoded.data<float>(), decoded.data<float>() + frames * MEL_BINS);

      // mel_replace_ops: the mel bins below the cutoff of the input's spectrum are the input's
      {
         std::vector<double> energy(MEL_BINS, 0.0);
         for (size_t t = 0; t < frames; ++t)
         {
            for (size_t m = 0; m < MEL_BINS; ++m)
            {
               energy[m] += std::exp(batch.lowpass_mel[t * MEL_BINS + m]);
            }
         }
         for (size_t m = 1; m < MEL_BINS; ++m)
         {
            energy[m] += energy[m - 1];
         }
         const size_t cutoff_melbin = static_cast<size_t>(find_cutoff(energy, 0.985));
         for (size_t t = 0; t < frames; ++t)
         {
            std::copy(batch.lowpass_mel.begin() + t * MEL_BINS, batch.lowpass_mel.begin() + t * MEL_BINS + cutoff_melbin,
               mel.begin() + t * MEL_BINS);
         }
      }

      // mel_spectrogram_to_waveform: the vocoder takes [1, 256, T]
      const size_t window = _vocoder_frames;
      if (window == 0 || window > frames)
      {
         throw std::runtime_error("generate_batch_stage3: unexpected vocoder window");
      }
      std::vector<float> waveform;
      size_t hop = 0;
      const size_t core = window - 2 * VOCODER_CONTEXT;
      for (size_t start = 0; start < frames;)
      {
         // The window starts VOCODER_CONTEXT frames before the part that is taken from it, but it stays inside the chunk;
         // where it touches the chunk's end, everything up to the end is valid.
         const size_t first = window == frames ? 0 : (start > VOCODER_CONTEXT ? std::min(start - VOCODER_CONTEXT, frames - window) : 0);
         const size_t end = (first + window >= frames) ? frames : std::min(start + core, frames);

         ov::Tensor vocoder_input = _vocoder_infer.get_input_tensor();
         if (vocoder_input.get_size() != window * MEL_BINS)
         {
            throw std::runtime_error("generate_batch_stage3: unexpected size of the vocoder's input");
         }
         float* in = vocoder_input.data<float>();
         for (size_t t = 0; t < window; ++t)
         {
            for (size_t m = 0; m < MEL_BINS; ++m)
            {
               in[m * window + t] = mel[(first + t) * MEL_BINS + m];
            }
         }
         _vocoder_infer.infer();
         const ov::Tensor vocoded = _vocoder_infer.get_output_tensor();
         const float* piece = vocoded.data<float>();
         if (hop == 0)
         {
            if (vocoded.get_size() <= 2 * VOCODER_EDGE || (vocoded.get_size() - 2 * VOCODER_EDGE) % window != 0)
            {
               throw std::runtime_error("generate_batch_stage3: unexpected size of the vocoder's output");
            }
            hop = (vocoded.get_size() - 2 * VOCODER_EDGE) / window;
            waveform.assign(frames * hop + 2 * VOCODER_EDGE, 0.f);
         }

         // the waveform's sample j is the window's sample j - first * hop; the first and the last window carry the edges
         const size_t from = start == 0 ? 0 : start * hop + VOCODER_EDGE;
         const size_t to = end == frames ? waveform.size() : end * hop + VOCODER_EDGE;
         std::copy(piece + (from - first * hop), piece + (to - first * hop), waveform.begin() + from);
         start = end;
      }

      waveform = postprocessing(waveform, batch.waveform_lowpass);

      // normalize by the maximum amplitude (to 0.5), and remove the mean
      float max_amp = 0.f;
      for (float v : waveform)
      {
         max_amp = std::max(max_amp, std::abs(v));
      }
      double sum = 0.0;
      for (auto& v : waveform)
      {
         v = 0.5f * v / max_amp;
         sum += v;
      }
      const float mean_amp = static_cast<float>(sum / static_cast<double>(waveform.size()));
      for (auto& v : waveform)
      {
         v -= mean_amp;
      }

      return waveform;
   }
}
