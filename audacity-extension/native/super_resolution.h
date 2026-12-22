// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "audio.h"
#include "job.h"

namespace openvino_audacity
{
double superResolutionSampleRate();

// Throws if the model isn't installed. The caller owns the job.
Job *createSuperResolutionJob(std::shared_ptr<AudioData> input, const std::string &root, const std::string &model,
                              const std::string &encoder, const std::string &diffusion, const std::string &decoder,
                              const std::string &cacheFolder, bool cacheEnabled, bool fiveSecondChunks, int steps,
                              double guidance, int64_t seed, bool normalizeRms);
} // namespace openvino_audacity
