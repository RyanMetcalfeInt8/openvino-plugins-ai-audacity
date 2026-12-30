// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Speech-to-Text with OpenVINO GenAI's ASRPipeline, the same way for every host (Audacity 3, Audacity 4): the generation
// settings (language, task, initial prompt, hotwords), transcribing a whole selection with the model's own timestamps or
// finding the speech first with voice activity detection (VAD) and transcribing each segment, progress and cancelling,
// and the labels that come out. No Audacity types in here.

#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <openvino/genai/automatic_speech_recognition/pipeline.hpp>

namespace ov_asr
{
   // The sample rate that Whisper needs.
   constexpr double kSampleRate = 16000.0;

   struct Language
   {
      const char* code; // what ASRGenerationConfig::language takes, e.g. "<|en|>"
      const char* name; // lower case English name, e.g. "english"
   };

   // The languages of Whisper, in the order to show them in (english first).
   const std::vector<Language>& Languages();

   // nullptr if there is no language with that (lower case) name or code.
   const Language* FindLanguage(const std::string& name_or_code);

   // Whether this build can do voice activity detection (OPENVINO_GENAI_ENABLE_VAD: it needs an OpenVINO GenAI that has
   // the experimental ov::genai::VAD).
   bool VadSupported();

   struct VadOptions
   {
      std::string model_path;
      size_t max_end_silence_ms = 800;
      size_t max_segment_ms = 20000;
      double speech_noise_threshold = 0.6;
   };

   struct Options
   {
      std::string device;                // "NPU" can't use an initial prompt or hotwords
      std::string task = "transcribe";   // or "translate"
      std::string language;              // a code from Languages(); empty: detect it
      std::string initial_prompt;
      std::string hotwords;
      std::optional<VadOptions> vad;     // set: find the speech with VAD, and label the segments it found
   };

   // A label that a transcription made. Times are in seconds from the start of the audio.
   struct Label
   {
      double start_ts = 0.0;
      double end_ts = 0.0;
      std::string text;
   };

   // All three are optional. They may be called from the thread that calls Transcribe().
   struct Callbacks
   {
      std::function<void(double)> progress;              // 0 to 1
      std::function<void(const std::string&)> message;   // what it is doing
      std::function<bool()> cancelled;                   // true: stop
   };

   // The generation settings for 'options' and the pipeline's model.
   ov::genai::ASRGenerationConfig MakeGenerationConfig(ov::genai::ASRPipeline& pipeline, const Options& options);

   // Transcribes mono audio at kSampleRate. Returns {} if cancelled. Throws if options.vad is set but VadSupported() is false.
   // Without VAD, the labels are the model's own timestamped chunks; with it, one label per speech segment that has text.
   std::vector<Label> Transcribe(ov::genai::ASRPipeline& pipeline, const std::vector<float>& samples,
      const Options& options, const Callbacks& callbacks = {});
}
