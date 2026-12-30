// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Text-to-Speech with OpenVINO GenAI's Text2SpeechPipeline (Kokoro), the same way for every host (Audacity 3, Audacity 4):
// the voices of a model folder, how to show them, the speaker embedding of a voice, and generating the speech for a piece
// of text. No Audacity types in here.

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ov_tts
{
   // The voices of a model: the names of the .bin files in its 'voices' folder, sorted. {} if there is no such folder.
   std::vector<std::string> ScanVoices(const std::filesystem::path& model_dir);

   // Kokoro names its voices <language><gender>_<name> (af_heart, bm_george). "af_heart [English (US), Female]"; any other
   // name is returned as it is.
   std::string VoiceDisplayLabel(const std::string& voice);

   // The language that the voice speaks: its first letter, if the name follows that convention.
   bool VoiceLanguagePrefix(const std::string& voice, char& prefix);

   // The voice prefix of a language code of the pipeline ("en-us" -> 'a'), or '\0' for a language that has none.
   char LanguageCodeToVoicePrefix(const std::string& language_code);

   // The file of a voice. With 'fall_back', a voice that doesn't exist is replaced by af_heart or else the first voice of
   // the model; without, it throws. Throws if the model has no voices.
   std::filesystem::path FindVoiceFile(const std::filesystem::path& model_dir, const std::string& voice, bool fall_back = false);

   struct Speech
   {
      std::vector<float> samples;
      uint32_t sample_rate = 0;
   };

   // One loaded model with one voice. Generating several pieces of text with the same Synthesizer loads the model once.
   class Synthesizer
   {
   public:
      // 'cache_dir' may be empty. Throws if the model or the voice can't be loaded.
      Synthesizer(const std::filesystem::path& model_dir, const std::string& device, const std::string& cache_dir,
         const std::string& voice, bool fall_back_to_default_voice = false);
      ~Synthesizer();

      // The speech for 'text', in 'language' (a code like "en-us"). Throws if the model made no audio.
      Speech Generate(const std::string& text, const std::string& language);

   private:
      struct Impl;
      std::unique_ptr<Impl> _impl;
   };
}
