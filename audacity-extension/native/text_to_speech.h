// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "extension_api.h"
#include "job.h"

namespace openvino_audacity
{
// Calls: tts.voiceCount, tts.voiceToken, tts.voiceName (the voices of an installed model).
int32_t dispatchTextToSpeech(std::string_view call, const ext_value *args, uint32_t count, ext_value &result);

// The voice tokens of an installed model. Throws if the model isn't installed.
std::vector<std::string> textToSpeechVoices(const std::string &root, const std::string &model);

// blocks: (start time in seconds, text) in order. Throws if the model isn't installed. The caller owns the job.
Job *createTextToSpeechJob(const std::string &root, const std::string &model, const std::string &device,
                           const std::string &cacheFolder, bool cacheEnabled, const std::string &voice,
                           const std::string &language, uint32_t channelCount,
                           const std::vector<std::pair<double, std::string>> &blocks);
} // namespace openvino_audacity
