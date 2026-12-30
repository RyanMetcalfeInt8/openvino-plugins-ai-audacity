// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "audiosr_runner.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>

namespace ov_audiosr
{
   namespace
   {
      // Segments overlap by 0.1 s (at 48 kHz), and are cross-faded to suppress transition artifacts.
      constexpr size_t kOverlapSamples = 4800;

      double Rms(const float* samples, size_t count)
      {
         if (count == 0)
         {
            return 0.0;
         }
         double sum_of_squares = 0.0;
         for (size_t i = 0; i < count; ++i)
         {
            sum_of_squares += static_cast<double>(samples[i]) * samples[i];
         }
         return std::sqrt(sum_of_squares / count);
      }

      // One chunk on its way through the stages.
      struct Chunk
      {
         double input_rms = 0.0;
         Batch batch;
         std::shared_ptr<AudioSR::AudioSRIntermediate> state;
      };

      using ChunkPtr = std::shared_ptr<Chunk>;
   }

   std::vector<std::pair<size_t, size_t>> ChunkSegments(size_t num_samples, size_t chunk_samples)
   {
      std::vector<std::pair<size_t, size_t>> segments;
      for (size_t offset = 0; offset < num_samples;)
      {
         if (!segments.empty())
         {
            offset -= std::min(kOverlapSamples, offset);
         }
         segments.emplace_back(offset, std::min(num_samples - offset, chunk_samples));
         offset += chunk_samples;
      }
      return segments;
   }

   size_t TotalSteps(size_t num_samples, size_t chunk_samples, int ddim_steps)
   {
      return ChunkSegments(num_samples, chunk_samples).size() * AudioSR::step_count(ddim_steps);
   }

   bool RunAudioSR(AudioSR& audio_sr,
      const float* input,
      size_t num_samples,
      const RunOptions& options,
      std::vector<float>& output,
      std::optional<CallbackParams> progress)
   {
      output.assign(num_samples, 0.f);

      const auto segments = ChunkSegments(num_samples, audio_sr.nchunk_samples());
      const size_t count = segments.size();
      if (count == 0)
      {
         return true;
      }

      // Stage 1: normalize, lowpass, mel spectrogram, VAE encoder. Stage 2: the diffusion (null if cancelled).
      // Stage 3: VAE decoder and vocoder.
      auto stage1 = [&](size_t index) -> ChunkPtr
      {
         auto chunk = std::make_shared<Chunk>();
         const float* samples = input + segments[index].first;
         const size_t samples_count = segments[index].second;
         chunk->input_rms = Rms(samples, samples_count);
         chunk->batch = audio_sr.normalize_and_pad(samples, samples_count);
         chunk->state = audio_sr.run_audio_sr_stage1(chunk->batch, options.seed);
         return chunk;
      };
      auto stage2 = [&](ChunkPtr chunk) -> ChunkPtr
      {
         chunk->state = audio_sr.run_audio_sr_stage2(chunk->state, options.unconditional_guidance_scale,
            options.ddim_steps, options.seed, progress);
         return chunk->state ? chunk : ChunkPtr{};
      };
      auto stage3 = [&](ChunkPtr chunk) -> std::vector<float>
      {
         return audio_sr.run_audio_sr_stage3(chunk->state, chunk->batch);
      };
      auto launch = [](auto&& function, auto&&... arguments)
      {
         return std::async(std::launch::async, function, arguments...);
      };

      auto place = [&](size_t index, std::vector<float>& waveform, double input_rms)
      {
         const size_t offset = segments[index].first;
         const size_t samples_count = segments[index].second;
         if (waveform.size() < samples_count)
         {
            throw std::runtime_error("Super resolution returned too few samples");
         }

         if (options.normalize_rms)
         {
            const double output_rms = Rms(waveform.data(), samples_count);
            const float scale = output_rms > 0.0 ? static_cast<float>(input_rms / output_rms) : 1.f;
            for (size_t i = 0; i < samples_count; ++i)
            {
               waveform[i] *= scale;
            }
         }

         // The first segment is not cross-faded.
         const size_t crossfade = index == 0 ? 0 : std::min(kOverlapSamples, samples_count);
         for (size_t i = 0; i < crossfade; ++i)
         {
            const float fade = static_cast<float>(i) / static_cast<float>(kOverlapSamples);
            output[offset + i] = output[offset + i] * (1.f - fade) + waveform[i] * fade;
         }
         std::memcpy(output.data() + offset + crossfade, waveform.data() + crossfade,
            (samples_count - crossfade) * sizeof(float));
      };

      // The pipeline: while the decoder works on chunk i, the diffusion works on chunk i + 1 and the encoder on chunk i + 2.
      auto first = stage1(0);
      auto diffusing = launch(stage2, first);
      std::future<ChunkPtr> preparing;
      if (count > 1)
      {
         preparing = launch(stage1, size_t(1));
      }
      ChunkPtr diffused = diffusing.get();
      ChunkPtr prepared = preparing.valid() ? preparing.get() : ChunkPtr{};
      if (!diffused)
      {
         return false;
      }

      for (size_t index = 0; index < count; ++index)
      {
         const double input_rms = diffused->input_rms;

         auto decoding = launch(stage3, diffused);
         std::future<ChunkPtr> next_diffusing;
         if (index + 1 < count)
         {
            next_diffusing = launch(stage2, prepared);
         }
         std::future<ChunkPtr> next_preparing;
         if (index + 2 < count)
         {
            next_preparing = launch(stage1, index + 2);
         }

         auto waveform = decoding.get();
         ChunkPtr next_diffused = next_diffusing.valid() ? next_diffusing.get() : ChunkPtr{};
         ChunkPtr next_prepared = next_preparing.valid() ? next_preparing.get() : ChunkPtr{};
         if (index + 1 < count && !next_diffused)
         {
            return false;
         }

         place(index, waveform, input_rms);
         diffused = std::move(next_diffused);
         prepared = std::move(next_prepared);
      }
      return true;
   }
}
