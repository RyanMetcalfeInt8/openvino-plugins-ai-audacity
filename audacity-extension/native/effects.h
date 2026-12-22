// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string_view>

#include "extension_api.h"

namespace openvino_audacity
{
// The one place that defines the effects' settings and how a job is started from them. The extension's JavaScript and
// the ov_bench command line tool both go through these calls, with settings given by name, so neither has a copy of
// the settings' names, defaults, ranges or the order of anything.
//
//   effects.describe(modelRoot)
//       -> JSON: {"effects":[{"id","title","input":{"kind":"audio"|"text","sampleRate","maxChannels","channels"},
//                 "settings":[{"id","name","type","default","min","max","step","unit","choices":[{"token","name"}],
//                              "repeatable","ui"}]}]}
//      Setting types: "model" and "device" (choices come from models.* and devices.*), "voice" (tts.voice*),
//      "choice", "bool", "int", "number", "string". "ui": false marks settings that are not meant for a dialog.
//      Defaults that depend on what is installed (the model, the device, the voice, voice activity detection) are
//      filled in for the given model root.
//   effects.inputRate(effectId, model) -> the sample rate the input audio must have (0 for text effects)
//   effects.validate(effectId, modelRoot, name, value, name, value, ...) -> "" or what is wrong
//   effects.start(effectId, modelRoot, name, value, name, value, ...) -> a job (run it with job.run)
//
// The name/value pairs are the settings by id. Values may be given as their natural type or as text ("1", "true");
// settings that are left out get their default. "input" (an audio object) is the audio for the audio effects;
// "cacheFolder" (string) and "cacheEnabled" (bool) control the model cache. A setting marked repeatable
// (text-to-speech's "textStart" and "text") may be given more than once; they pair up in order.
int32_t dispatchEffects(std::string_view call, const ext_value *args, uint32_t count, ext_value &result);
} // namespace openvino_audacity
