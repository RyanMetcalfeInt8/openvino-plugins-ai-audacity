// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Runs AudioSR over a whole channel of audio, the same way for every host (Audacity 3, Audacity 4): splits it into chunks
// that overlap a little, runs the three stages of AudioSR on them (overlapping the stages of different chunks, so that
// the devices of the stages work at the same time), optionally brings the loudness back to the input's, and cross-fades the
// chunks. No Audacity types in here.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "audio_sr.h"

namespace ov_audiosr
{
   struct RunOptions
   {
      double unconditional_guidance_scale = 3.5;
      int ddim_steps = 50;
      int64_t seed = 42;

      // Scale each chunk of the result to the RMS of the same chunk of the input.
      bool normalize_rms = true;
   };

   // The chunks (offset, count) a signal of 'num_samples' samples (48 kHz) is processed in. They overlap by 0.1 s; the
   // overlap is cross-faded.
   std::vector<std::pair<size_t, size_t>> ChunkSegments(size_t num_samples, size_t chunk_samples);

   // How many progress callbacks (CallbackParams) RunAudioSR makes for a signal of 'num_samples' samples.
   size_t TotalSteps(size_t num_samples, size_t chunk_samples, int ddim_steps);

   // Super resolution of one channel. 'output' gets num_samples samples. Returns false if cancelled (the callback in
   // 'progress' returned false). Exceptions of the models are passed on.
   bool RunAudioSR(AudioSR& audio_sr,
      const float* input,
      size_t num_samples,
      const RunOptions& options,
      std::vector<float>& output,
      std::optional<CallbackParams> progress = {});
}
