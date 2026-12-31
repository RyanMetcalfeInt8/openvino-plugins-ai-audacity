// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "tts.h"
#include "model_manager/path_utils.h"
#include "utils/perf_log.h"

#include <algorithm>
#include <fstream>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <system_error>

#include <openvino/genai/speech_generation/text2speech_pipeline.hpp>
#include <openvino/openvino.hpp>

namespace ov_tts
{
   namespace fs = std::filesystem;

   namespace
   {
      ov::Tensor LoadSpeakerEmbedding(const fs::path& path, const ov::Shape& shape)
      {
         const size_t elements = std::accumulate(shape.begin(), shape.end(), size_t{ 1 }, std::multiplies<size_t>());
         const size_t bytes = elements * sizeof(float);

         std::ifstream input(path, std::ios::binary);
         if (!input)
         {
            throw std::runtime_error("Failed to open speaker embedding file: " + toUtf8(path));
         }

         ov::Tensor embedding(ov::element::f32, shape);
         input.read(reinterpret_cast<char*>(embedding.data<float>()), static_cast<std::streamsize>(bytes));
         if (!input || static_cast<size_t>(input.gcount()) != bytes)
         {
            throw std::runtime_error("Speaker embedding file size does not match the expected model embedding shape.");
         }
         return embedding;
      }
   }

   std::vector<std::string> ScanVoices(const fs::path& model_dir)
   {
      std::vector<std::string> voices;
      const fs::path folder = model_dir / "voices";
      std::error_code error;
      if (!fs::is_directory(folder, error))
      {
         return voices;
      }
      for (const auto& entry : fs::directory_iterator(folder, error))
      {
         if (entry.is_regular_file() && entry.path().extension() == ".bin")
         {
            voices.push_back(toUtf8(entry.path().stem()));
         }
      }
      std::sort(voices.begin(), voices.end());
      return voices;
   }

   std::string VoiceDisplayLabel(const std::string& voice)
   {
      // <language><gender>_<name>, e.g. af_heart, bm_george, pf_dora
      if (voice.size() < 4 || voice[2] != '_')
      {
         return voice;
      }

      std::string language;
      switch (voice[0])
      {
      case 'a': language = "English (US)"; break;
      case 'b': language = "English (UK)"; break;
      case 'e': language = "Spanish"; break;
      case 'f': language = "French"; break;
      case 'h': language = "Hindi"; break;
      case 'i': language = "Italian"; break;
      case 'j': language = "Japanese"; break;
      case 'p': language = "Portuguese (Brazil)"; break;
      case 'z': language = "Chinese"; break;
      default:
         return voice;
      }

      std::string gender;
      switch (voice[1])
      {
      case 'm': gender = "Male"; break;
      case 'f': gender = "Female"; break;
      default:
         return voice;
      }

      return voice + " [" + language + ", " + gender + "]";
   }

   bool VoiceLanguagePrefix(const std::string& voice, char& prefix)
   {
      if (voice.size() < 4 || voice[2] != '_')
      {
         return false;
      }

      switch (voice[0])
      {
      case 'a':
      case 'b':
      case 'e':
      case 'f':
      case 'h':
      case 'i':
      case 'j':
      case 'p':
      case 'z':
         prefix = voice[0];
         return true;
      default:
         return false;
      }
   }

   char LanguageCodeToVoicePrefix(const std::string& language_code)
   {
      if (language_code == "en-us") return 'a';
      if (language_code == "en-gb") return 'b';
      if (language_code == "es") return 'e';
      if (language_code == "fr-fr") return 'f';
      if (language_code == "hi") return 'h';
      if (language_code == "it") return 'i';
      if (language_code == "pt-br") return 'p';
      return '\0';
   }

   fs::path FindVoiceFile(const fs::path& model_dir, const std::string& voice, bool fall_back)
   {
      const fs::path voices_dir = model_dir / "voices";
      std::error_code error;
      if (!fs::is_directory(voices_dir, error))
      {
         throw std::runtime_error("The selected model folder does not contain a 'voices' directory.");
      }

      if (!voice.empty())
      {
         const fs::path requested = voices_dir / fs::u8path(voice + ".bin");
         if (fs::is_regular_file(requested, error))
         {
            return requested;
         }
         if (!fall_back)
         {
            throw std::runtime_error("The selected voice is not installed");
         }
      }

      const fs::path preferred = voices_dir / "af_heart.bin";
      if (fs::is_regular_file(preferred, error))
      {
         return preferred;
      }

      const auto voices = ScanVoices(model_dir);
      if (voices.empty())
      {
         throw std::runtime_error("No speaker embedding .bin files were found in the model 'voices' directory.");
      }
      return voices_dir / fs::u8path(voices.front() + ".bin");
   }

   struct Synthesizer::Impl
   {
      Impl(const fs::path& model_dir, const std::string& device, const std::string& cache_dir, const std::string& voice,
         bool fall_back)
         : pipeline(toUtf8(model_dir), device, CompileProperties(device, cache_dir))
         , embedding(LoadSpeakerEmbedding(FindVoiceFile(model_dir, voice, fall_back), pipeline.get_speaker_embedding_shape()))
      {
      }

      static ov::AnyMap CompileProperties(const std::string& device, const std::string& cache_dir)
      {
         ov::AnyMap properties;
         if (!cache_dir.empty() && device != "CPU")
         {
            properties[ov::cache_dir.name()] = cache_dir;
         }
         return properties;
      }

      ov::genai::Text2SpeechPipeline pipeline;
      ov::Tensor embedding;
   };

   Synthesizer::Synthesizer(const fs::path& model_dir, const std::string& device, const std::string& cache_dir,
      const std::string& voice, bool fall_back_to_default_voice)
      : _impl((ov_perf::LoadScope("Text-to-Speech model [" + device + "]"),
               std::make_unique<Impl>(model_dir, device, cache_dir, voice, fall_back_to_default_voice)))
   {
   }

   Synthesizer::~Synthesizer() = default;

   Speech Synthesizer::Generate(const std::string& text, const std::string& language)
   {
      ov::AnyMap properties{ { "language", language } };
      auto generated = _impl->pipeline.generate(text, _impl->embedding, properties);
      if (generated.speeches.empty() || generated.output_sample_rate == 0)
      {
         throw std::runtime_error("Text-to-speech generation returned no audio");
      }

      const auto& waveform = generated.speeches[0];
      if (waveform.get_element_type() != ov::element::f32)
      {
         throw std::runtime_error("Text-to-speech generation returned unsupported audio");
      }

      Speech speech;
      speech.samples.assign(waveform.data<const float>(), waveform.data<const float>() + waveform.get_size());
      speech.sample_rate = static_cast<uint32_t>(generated.output_sample_rate);
      if (speech.samples.empty())
      {
         throw std::runtime_error("Text-to-speech generation returned no audio");
      }
      return speech;
   }
}
