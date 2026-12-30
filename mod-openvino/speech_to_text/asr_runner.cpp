// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "asr_runner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

#ifdef OPENVINO_GENAI_ENABLE_VAD
// Experimental OpenVINO GenAI API, not in every GenAI build. See OPENVINO_GENAI_ENABLE_VAD in CMakeLists.txt.
#include <openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp>
#endif

namespace ov_asr
{
   const std::vector<Language>& Languages()
   {
      static const std::vector<Language> languages = {
         { "<|en|>", "english" },
         { "<|af|>", "afrikaans" },
         { "<|sq|>", "albanian" },
         { "<|am|>", "amharic" },
         { "<|ar|>", "arabic" },
         { "<|hy|>", "armenian" },
         { "<|as|>", "assamese" },
         { "<|az|>", "azerbaijani" },
         { "<|ba|>", "bashkir" },
         { "<|eu|>", "basque" },
         { "<|be|>", "belarusian" },
         { "<|bn|>", "bengali" },
         { "<|bs|>", "bosnian" },
         { "<|br|>", "breton" },
         { "<|bg|>", "bulgarian" },
         { "<|ca|>", "catalan" },
         { "<|zh|>", "chinese" },
         { "<|hr|>", "croatian" },
         { "<|cs|>", "czech" },
         { "<|da|>", "danish" },
         { "<|nl|>", "dutch" },
         { "<|et|>", "estonian" },
         { "<|fo|>", "faroese" },
         { "<|fi|>", "finnish" },
         { "<|fr|>", "french" },
         { "<|gl|>", "galician" },
         { "<|ka|>", "georgian" },
         { "<|de|>", "german" },
         { "<|el|>", "greek" },
         { "<|gu|>", "gujarati" },
         { "<|ht|>", "haitian creole" },
         { "<|ha|>", "hausa" },
         { "<|haw|>", "hawaiian" },
         { "<|he|>", "hebrew" },
         { "<|hi|>", "hindi" },
         { "<|hu|>", "hungarian" },
         { "<|is|>", "icelandic" },
         { "<|id|>", "indonesian" },
         { "<|it|>", "italian" },
         { "<|ja|>", "japanese" },
         { "<|jw|>", "javanese" },
         { "<|kn|>", "kannada" },
         { "<|kk|>", "kazakh" },
         { "<|km|>", "khmer" },
         { "<|ko|>", "korean" },
         { "<|lo|>", "lao" },
         { "<|la|>", "latin" },
         { "<|lv|>", "latvian" },
         { "<|ln|>", "lingala" },
         { "<|lt|>", "lithuanian" },
         { "<|lb|>", "luxembourgish" },
         { "<|mk|>", "macedonian" },
         { "<|mg|>", "malagasy" },
         { "<|ms|>", "malay" },
         { "<|ml|>", "malayalam" },
         { "<|mt|>", "maltese" },
         { "<|mi|>", "maori" },
         { "<|mr|>", "marathi" },
         { "<|mn|>", "mongolian" },
         { "<|my|>", "myanmar" },
         { "<|ne|>", "nepali" },
         { "<|no|>", "norwegian" },
         { "<|nn|>", "nynorsk" },
         { "<|oc|>", "occitan" },
         { "<|ps|>", "pashto" },
         { "<|fa|>", "persian" },
         { "<|pl|>", "polish" },
         { "<|pt|>", "portuguese" },
         { "<|pa|>", "punjabi" },
         { "<|ro|>", "romanian" },
         { "<|ru|>", "russian" },
         { "<|sa|>", "sanskrit" },
         { "<|sr|>", "serbian" },
         { "<|sn|>", "shona" },
         { "<|sd|>", "sindhi" },
         { "<|si|>", "sinhala" },
         { "<|sk|>", "slovak" },
         { "<|sl|>", "slovenian" },
         { "<|so|>", "somali" },
         { "<|es|>", "spanish" },
         { "<|su|>", "sundanese" },
         { "<|sw|>", "swahili" },
         { "<|sv|>", "swedish" },
         { "<|tl|>", "tagalog" },
         { "<|tg|>", "tajik" },
         { "<|ta|>", "tamil" },
         { "<|tt|>", "tatar" },
         { "<|te|>", "telugu" },
         { "<|th|>", "thai" },
         { "<|bo|>", "tibetan" },
         { "<|tr|>", "turkish" },
         { "<|tk|>", "turkmen" },
         { "<|uk|>", "ukrainian" },
         { "<|ur|>", "urdu" },
         { "<|uz|>", "uzbek" },
         { "<|vi|>", "vietnamese" },
         { "<|cy|>", "welsh" },
         { "<|yi|>", "yiddish" },
         { "<|yo|>", "yoruba" },
      };
      return languages;
   }

   const Language* FindLanguage(const std::string& name_or_code)
   {
      for (const auto& language : Languages())
      {
         if (name_or_code == language.name || name_or_code == language.code)
         {
            return &language;
         }
      }
      return nullptr;
   }

   bool VadSupported()
   {
#ifdef OPENVINO_GENAI_ENABLE_VAD
      return true;
#else
      return false;
#endif
   }

   namespace
   {
      bool IsCancelled(const Callbacks& callbacks)
      {
         return callbacks.cancelled && callbacks.cancelled();
      }

      void Report(const Callbacks& callbacks, double progress)
      {
         if (callbacks.progress)
         {
            callbacks.progress(std::clamp(progress, 0.0, 1.0));
         }
      }

      void Say(const Callbacks& callbacks, const std::string& message)
      {
         if (callbacks.message)
         {
            callbacks.message(message);
         }
      }

      // ASRPipeline works through the audio in 30 second windows, and calls the streamer once for each of them; that is
      // what the progress is estimated from. Cancelling a run in the middle of a window works through the streamer too.
      class WindowStreamer : public ov::genai::StreamerBase
      {
      public:
         WindowStreamer(const Callbacks& callbacks, size_t total_samples, bool report_progress)
            : _callbacks(callbacks), _report_progress(report_progress)
         {
            const size_t window = static_cast<size_t>(30 * kSampleRate);
            const size_t windows = std::max<size_t>(1, (total_samples + window - 1) / window);
            _expected_calls = windows + 1;
         }

         ov::genai::StreamingStatus write(int64_t) override
         {
            return ov::genai::StreamingStatus::RUNNING;
         }

         ov::genai::StreamingStatus write(const std::vector<int64_t>&) override
         {
            if (_report_progress)
            {
               ++_calls;
               Report(_callbacks, static_cast<double>(_calls) / static_cast<double>(_expected_calls));
            }
            return IsCancelled(_callbacks) ? ov::genai::StreamingStatus::CANCEL : ov::genai::StreamingStatus::RUNNING;
         }

         void end() override {}

      private:
         Callbacks _callbacks;
         bool _report_progress;
         size_t _expected_calls = 1;
         size_t _calls = 0;
      };

#ifdef OPENVINO_GENAI_ENABLE_VAD
      std::string Trim(const std::string& text)
      {
         const auto first = text.find_first_not_of(" \t\r\n");
         if (first == std::string::npos)
         {
            return {};
         }
         return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
      }
#endif

      // The whole selection in one generate() call. The labels are the model's timestamped chunks.
      std::vector<Label> TranscribeWholeSelection(ov::genai::ASRPipeline& pipeline, const ov::genai::ASRGenerationConfig& config,
         const std::vector<float>& samples, const Callbacks& callbacks)
      {
         Say(callbacks, "Running Speech-to-Text using OpenVINO");
         auto streamer = std::make_shared<WindowStreamer>(callbacks, samples.size(), true);
         auto result = pipeline.generate(samples, config, streamer);
         if (IsCancelled(callbacks))
         {
            return {};
         }

         std::vector<Label> labels;
         if (result.chunks && !result.chunks->empty())
         {
            for (const auto& chunk : result.chunks->front())
            {
               const double end = chunk.end_ts < 0.0F ? chunk.start_ts : chunk.end_ts;
               labels.push_back({ chunk.start_ts, end, chunk.text });
            }
         }
         else if (!result.texts.empty())
         {
            // a model that doesn't make timestamps: one label for everything
            labels.push_back({ 0.0, static_cast<double>(samples.size()) / kSampleRate, result.texts[0] });
         }
         return labels;
      }

#ifdef OPENVINO_GENAI_ENABLE_VAD
      // Finds the speech with VAD first, then transcribes each segment separately. The labels come from the VAD's timestamps.
      std::vector<Label> TranscribeWithVad(ov::genai::ASRPipeline& pipeline, const ov::genai::ASRGenerationConfig& config,
         const std::vector<float>& samples, const VadOptions& vad_options, const Callbacks& callbacks)
      {
         Say(callbacks, "Detecting speech (VAD)");

         // Timestamps are in seconds from the start of 'samples'.
         std::vector<ov::genai::SpeechTimestamp> segments;
         {
            ov::genai::VAD vad(vad_options.model_path, "CPU");
            auto results = vad.get_speech_timestamps(samples,
               ov::genai::max_end_silence_time_ms(vad_options.max_end_silence_ms),
               ov::genai::max_single_segment_time_ms(vad_options.max_segment_ms),
               ov::genai::speech_noise_threshold(vad_options.speech_noise_threshold));
            if (!results.empty())
            {
               segments = std::move(results.front());
            }
         }

         // Each segment is a separate generate() call, so progress is tracked per segment.
         auto streamer = std::make_shared<WindowStreamer>(callbacks, 0, false);
         std::vector<Label> labels;
         for (size_t index = 0; index < segments.size(); ++index)
         {
            if (IsCancelled(callbacks))
            {
               return {};
            }
            Say(callbacks, "Running Speech-to-Text using OpenVINO (segment " + std::to_string(index + 1) + " of " +
               std::to_string(segments.size()) + ")");

            const auto& segment = segments[index];
            size_t first = static_cast<size_t>(std::max(0.0, segment.start_ts) * kSampleRate);
            size_t last = static_cast<size_t>(std::max(0.0, segment.end_ts) * kSampleRate);
            first = std::min(first, samples.size());
            last = std::min(last, samples.size());
            if (last > first)
            {
               const std::vector<float> audio(samples.begin() + first, samples.begin() + last);
               auto result = pipeline.generate(audio, config, streamer);
               if (IsCancelled(callbacks))
               {
                  return {};
               }

               const std::string text = Trim(result.texts.empty() ? std::string{} : result.texts.front());
               if (!text.empty())
               {
                  labels.push_back({ segment.start_ts, std::max(segment.start_ts, segment.end_ts), text });
               }
            }
            Report(callbacks, static_cast<double>(index + 1) / static_cast<double>(segments.size()));
         }
         return labels;
      }
#endif
   }

   ov::genai::ASRGenerationConfig MakeGenerationConfig(ov::genai::ASRPipeline& pipeline, const Options& options)
   {
      auto config = pipeline.get_generation_config();
      config.max_new_tokens = std::numeric_limits<size_t>::max();

      if (config.is_multilingual)
      {
         config.task = options.task;
         if (options.language.empty())
         {
            config.language = std::optional<std::string>{};
         }
         else
         {
            config.language = options.language;
         }
      }

      // Initial prompts and hotwords aren't supported on the NPU yet.
      if (options.device != "NPU")
      {
         if (!options.initial_prompt.empty())
         {
            config.initial_prompt = options.initial_prompt;
         }
         if (!options.hotwords.empty())
         {
            config.hotwords = options.hotwords;
         }
      }

      // With VAD, the label times come from the VAD alone, so the model's timestamps aren't needed.
      config.return_timestamps = !options.vad.has_value();
      return config;
   }

   std::vector<Label> Transcribe(ov::genai::ASRPipeline& pipeline, const std::vector<float>& samples,
      const Options& options, const Callbacks& callbacks)
   {
      const auto config = MakeGenerationConfig(pipeline, options);

      if (options.vad)
      {
#ifdef OPENVINO_GENAI_ENABLE_VAD
         return TranscribeWithVad(pipeline, config, samples, *options.vad, callbacks);
#else
         throw std::runtime_error("Voice Activity Detection is not supported by this build.");
#endif
      }
      return TranscribeWholeSelection(pipeline, config, samples, callbacks);
   }
}
