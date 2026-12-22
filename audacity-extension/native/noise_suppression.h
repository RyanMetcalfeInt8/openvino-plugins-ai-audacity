// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "audio.h"
#include "job.h"

namespace openvino_audacity
{
// The sample rate the model works at; the input has to be given at this rate.
double noiseSuppressionSampleRate(std::string_view model);

// Throws if the model isn't installed. The caller owns the job.
Job *createNoiseSuppressionJob(std::shared_ptr<AudioData> input, const std::string &root, const std::string &model,
                               const std::string &device, const std::string &cacheFolder, bool cacheEnabled,
                               double attenuation, bool postFilter);
} // namespace openvino_audacity
