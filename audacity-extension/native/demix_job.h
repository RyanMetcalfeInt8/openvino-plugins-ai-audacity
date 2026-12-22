// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "audio.h"
#include "extension_api.h"
#include "job.h"

namespace openvino_audacity
{
// Calls: demix.modes (the separation modes a model supports, with labels that say what comes out).
int32_t dispatchDemixJob(std::string_view call, const ext_value *args, uint32_t count, ext_value &result);

double demixSampleRate();

// "" if the model can do the mode ("all" or "instrumental"), else why not.
std::string demixModeError(std::string_view effect, std::string_view model, std::string_view mode);

// effect: "music-separation", "reverb-removal" or "music-restoration". Throws if the model isn't installed.
// The caller owns the job.
Job *createDemixJob(std::shared_ptr<AudioData> input, const std::string &effect, const std::string &root,
                    const std::string &model, const std::string &device, const std::string &cacheFolder,
                    bool cacheEnabled, int overlaps, const std::string &mode);
} // namespace openvino_audacity
