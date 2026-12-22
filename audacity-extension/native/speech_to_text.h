// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <memory>
#include <string>

#include "audio.h"
#include "job.h"

namespace openvino_audacity
{
double speechToTextSampleRate();

// Throws if the model (or, with useVad, a VAD model) isn't installed. The caller owns the job.
Job *createSpeechToTextJob(std::shared_ptr<AudioData> input, const std::string &root, const std::string &model,
                           const std::string &device, const std::string &cacheFolder, bool cacheEnabled,
                           const std::string &task, const std::string &language, const std::string &initialPrompt,
                           const std::string &hotwords, bool useVad, double vadEndSilenceMs, double vadMaxSegmentMs,
                           double vadThreshold);
} // namespace openvino_audacity
