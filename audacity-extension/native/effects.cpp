// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "effects.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio.h"
#include "demix_job.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"
#include "native_object.h"
#include "noise_suppression.h"
#include "speech_to_text.h"
#include "super_resolution.h"
#include "text_to_speech.h"

namespace openvino_audacity
{
namespace
{
struct Choice
{
   std::string token;
   std::string name;
};

enum class Type
{
   Model,
   Device,
   Voice,
   Choice,
   Bool,
   Int,
   Number,
   String,
};

struct Setting
{
   std::string id;
   std::string name;
   Type type = Type::String;
   std::string defaultValue; // text; "" for settings whose default depends on what is installed, or that have none
   bool hasRange = false;
   double min = 0.0;
   double max = 0.0;
   double step = 0.0;
   std::string unit;
   std::vector<Choice> choices;
   bool repeatable = false;
   bool ui = true;
   bool available = true; // false: this build can't do it (e.g. VAD in a build without OPENVINO_GENAI_ENABLE_VAD); the dialog greys it out
};

// A value after it was checked and converted to the type of its setting.
struct Value
{
   double number = 0.0;
   bool flag = false;
   std::string text;
};

struct Context
{
   std::string root;
   std::string cacheFolder;
   bool cacheEnabled = false;
   std::shared_ptr<AudioData> audio;
};

class Resolved
{
 public:
   const std::vector<Value> &all(const std::string &id) const
   {
      const auto found = mValues.find(id);
      if (found == mValues.end())
      {
         throw std::logic_error("setting not resolved: " + id);
      }
      return found->second;
   }
   const Value &one(const std::string &id) const
   {
      const auto &values = all(id);
      if (values.empty())
      {
         throw std::logic_error("setting has no value: " + id);
      }
      return values.front();
   }
   const std::string &text(const std::string &id) const { return one(id).text; }
   double number(const std::string &id) const { return one(id).number; }
   bool flag(const std::string &id) const { return one(id).flag; }
   bool has(const std::string &id) const
   {
      const auto found = mValues.find(id);
      return found != mValues.end() && !found->second.empty();
   }
   std::map<std::string, std::vector<Value>> &values() { return mValues; }

 private:
   std::map<std::string, std::vector<Value>> mValues;
};

struct Effect
{
   std::string id; // also the name of the effect's models in the catalog
   std::string title;
   bool textInput = false;
   uint32_t maxChannels = 2;
   uint32_t channels = 0; // fixed channel count, 0 = as the source
   std::vector<Setting> settings;
   std::function<double(std::string_view)> inputRate;
   // Checks that need more than one setting. Returns what is wrong, or "".
   std::function<std::string(const Resolved &, const Context &)> check;
   std::function<Job *(const Resolved &, const Context &)> create;
};

// ---------------------------------------------------------------------------------------------------------------
// The definitions

Setting model()
{
   Setting s;
   s.id = "model";
   s.name = "Model";
   s.type = Type::Model;
   return s;
}

Setting device(const std::string &id = "device", const std::string &name = "Device")
{
   Setting s;
   s.id = id;
   s.name = name;
   s.type = Type::Device;
   return s;
}

Setting choice(std::string id, std::string name, std::string def, std::vector<Choice> choices)
{
   Setting s;
   s.id = std::move(id);
   s.name = std::move(name);
   s.type = Type::Choice;
   s.defaultValue = std::move(def);
   s.choices = std::move(choices);
   return s;
}

Setting boolean(std::string id, std::string name, std::string def)
{
   Setting s;
   s.id = std::move(id);
   s.name = std::move(name);
   s.type = Type::Bool;
   s.defaultValue = std::move(def);
   return s;
}

Setting numeric(Type type, std::string id, std::string name, std::string def, double min, double max, double step,
                std::string unit = {})
{
   Setting s;
   s.id = std::move(id);
   s.name = std::move(name);
   s.type = type;
   s.defaultValue = std::move(def);
   s.hasRange = true;
   s.min = min;
   s.max = max;
   s.step = step;
   s.unit = std::move(unit);
   return s;
}

Setting string(std::string id, std::string name, std::string def = {})
{
   Setting s;
   s.id = std::move(id);
   s.name = std::move(name);
   s.type = Type::String;
   s.defaultValue = std::move(def);
   return s;
}

const std::vector<Choice> &whisperLanguages()
{
   static const std::vector<Choice> languages = [] {
      const char *const table[][2] = {
         {"auto", "Automatic"}, {"<|en|>", "English"}, {"<|af|>", "Afrikaans"}, {"<|sq|>", "Albanian"},
         {"<|am|>", "Amharic"}, {"<|ar|>", "Arabic"}, {"<|hy|>", "Armenian"}, {"<|as|>", "Assamese"},
         {"<|az|>", "Azerbaijani"}, {"<|ba|>", "Bashkir"}, {"<|eu|>", "Basque"}, {"<|be|>", "Belarusian"},
         {"<|bn|>", "Bengali"}, {"<|bs|>", "Bosnian"}, {"<|br|>", "Breton"}, {"<|bg|>", "Bulgarian"},
         {"<|ca|>", "Catalan"}, {"<|zh|>", "Chinese"}, {"<|hr|>", "Croatian"}, {"<|cs|>", "Czech"},
         {"<|da|>", "Danish"}, {"<|nl|>", "Dutch"}, {"<|et|>", "Estonian"}, {"<|fo|>", "Faroese"},
         {"<|fi|>", "Finnish"}, {"<|fr|>", "French"}, {"<|gl|>", "Galician"}, {"<|ka|>", "Georgian"},
         {"<|de|>", "German"}, {"<|el|>", "Greek"}, {"<|gu|>", "Gujarati"}, {"<|ht|>", "Haitian Creole"},
         {"<|ha|>", "Hausa"}, {"<|haw|>", "Hawaiian"}, {"<|he|>", "Hebrew"}, {"<|hi|>", "Hindi"},
         {"<|hu|>", "Hungarian"}, {"<|is|>", "Icelandic"}, {"<|id|>", "Indonesian"}, {"<|it|>", "Italian"},
         {"<|ja|>", "Japanese"}, {"<|jw|>", "Javanese"}, {"<|kn|>", "Kannada"}, {"<|kk|>", "Kazakh"},
         {"<|km|>", "Khmer"}, {"<|ko|>", "Korean"}, {"<|lo|>", "Lao"}, {"<|la|>", "Latin"},
         {"<|lv|>", "Latvian"}, {"<|ln|>", "Lingala"}, {"<|lt|>", "Lithuanian"}, {"<|lb|>", "Luxembourgish"},
         {"<|mk|>", "Macedonian"}, {"<|mg|>", "Malagasy"}, {"<|ms|>", "Malay"}, {"<|ml|>", "Malayalam"},
         {"<|mt|>", "Maltese"}, {"<|mi|>", "Maori"}, {"<|mr|>", "Marathi"}, {"<|mn|>", "Mongolian"},
         {"<|my|>", "Myanmar"}, {"<|ne|>", "Nepali"}, {"<|no|>", "Norwegian"}, {"<|nn|>", "Nynorsk"},
         {"<|oc|>", "Occitan"}, {"<|ps|>", "Pashto"}, {"<|fa|>", "Persian"}, {"<|pl|>", "Polish"},
         {"<|pt|>", "Portuguese"}, {"<|pa|>", "Punjabi"}, {"<|ro|>", "Romanian"}, {"<|ru|>", "Russian"},
         {"<|sa|>", "Sanskrit"}, {"<|sr|>", "Serbian"}, {"<|sn|>", "Shona"}, {"<|sd|>", "Sindhi"},
         {"<|si|>", "Sinhala"}, {"<|sk|>", "Slovak"}, {"<|sl|>", "Slovenian"}, {"<|so|>", "Somali"},
         {"<|es|>", "Spanish"}, {"<|su|>", "Sundanese"}, {"<|sw|>", "Swahili"}, {"<|sv|>", "Swedish"},
         {"<|tl|>", "Tagalog"}, {"<|tg|>", "Tajik"}, {"<|ta|>", "Tamil"}, {"<|tt|>", "Tatar"},
         {"<|te|>", "Telugu"}, {"<|th|>", "Thai"}, {"<|bo|>", "Tibetan"}, {"<|tr|>", "Turkish"},
         {"<|tk|>", "Turkmen"}, {"<|uk|>", "Ukrainian"}, {"<|ur|>", "Urdu"}, {"<|uz|>", "Uzbek"},
         {"<|vi|>", "Vietnamese"}, {"<|cy|>", "Welsh"}, {"<|yi|>", "Yiddish"}, {"<|yo|>", "Yoruba"}};
      std::vector<Choice> result;
      for (const auto &entry : table)
      {
         result.push_back({entry[0], entry[1]});
      }
      return result;
   }();
   return languages;
}

std::vector<Effect> makeEffects()
{
   std::vector<Effect> effects;

   // Music Separation, Reverb Removal and Music Restoration share everything but their modes.
   auto demix = [&](const std::string &id, const std::string &title, std::vector<Choice> modes) {
      Effect effect;
      effect.id = id;
      effect.title = title;
      effect.inputRate = [](std::string_view) { return demixSampleRate(); };
      effect.settings.push_back(model());
      if (!modes.empty())
      {
         effect.settings.push_back(choice("mode", "Separation Mode", "all", std::move(modes)));
      }
      effect.settings.push_back(device());
      effect.settings.push_back(numeric(Type::Int, "overlaps", "Overlaps", "2", 1, 8, 1));
      const bool hasModes = effect.settings.size() == 4;
      effect.check = [id, hasModes](const Resolved &r, const Context &) {
         return demixModeError(id, r.text("model"), hasModes ? r.text("mode") : "all");
      };
      effect.create = [id, hasModes](const Resolved &r, const Context &c) {
         return createDemixJob(c.audio, id, c.root, r.text("model"), r.text("device"), c.cacheFolder, c.cacheEnabled,
                               static_cast<int>(r.number("overlaps")), hasModes ? r.text("mode") : "all");
      };
      effects.push_back(std::move(effect));
   };
   demix("music-separation", "Music Separation",
         {{"all", "Stems of the model"}, {"instrumental", "One stem and the remainder"}});
   demix("music-restoration", "Music Restoration", {});
   demix("reverb-removal", "Reverb Removal", {{"all", "No Reverb"}, {"instrumental", "No Reverb and Only Reverb"}});

   {
      Effect effect;
      effect.id = "noise-suppression";
      effect.title = "Noise Suppression";
      effect.inputRate = [](std::string_view model) { return noiseSuppressionSampleRate(model); };
      effect.settings = {model(), device(),
                         numeric(Type::Number, "attenuation", "Attenuation Limit", "100", 0, 100, 1, "dB"),
                         boolean("postFilter", "Run DeepFilterNet3 post-filter", "false")};
      effect.check = [](const Resolved &r, const Context &) -> std::string {
         if (r.flag("postFilter") && r.text("model") != "noise_suppression_deepfilternet3")
         {
            return "The post-filter is available only with DeepFilterNet3";
         }
         return {};
      };
      effect.create = [](const Resolved &r, const Context &c) {
         return createNoiseSuppressionJob(c.audio, c.root, r.text("model"), r.text("device"), c.cacheFolder,
                                          c.cacheEnabled, r.number("attenuation"), r.flag("postFilter"));
      };
      effects.push_back(std::move(effect));
   }
   {
      Effect effect;
      effect.id = "super-resolution";
      effect.title = "Super Resolution";
      effect.inputRate = [](std::string_view) { return superResolutionSampleRate(); };
      effect.settings = {model(),
                         device("encoder", "Encoder Device"),
                         device("diffusion", "Diffusion Device"),
                         device("decoder", "Decoder Device"),
                         choice("chunkSize", "Chunk Size", "10", {{"10", "10.24 seconds"}, {"5", "5.12 seconds"}}),
                         numeric(Type::Int, "steps", "Steps", "50", 1, 100, 1),
                         numeric(Type::Number, "guidance", "Guidance Scale", "3.5", 1, 10, 0.1),
                         numeric(Type::Int, "seed", "Seed", "42", 0, 2147483647, 1),
                         boolean("normalizeRms", "Normalize Output RMS", "true")};
      effect.create = [](const Resolved &r, const Context &c) {
         return createSuperResolutionJob(c.audio, c.root, r.text("model"), r.text("encoder"), r.text("diffusion"),
                                         r.text("decoder"), c.cacheFolder, c.cacheEnabled, r.text("chunkSize") == "5",
                                         static_cast<int>(r.number("steps")), r.number("guidance"),
                                         static_cast<int64_t>(r.number("seed")), r.flag("normalizeRms"));
      };
      effects.push_back(std::move(effect));
   }
   {
      Effect effect;
      effect.id = "speech-to-text";
      effect.title = "Speech-to-Text";
      effect.channels = 1;
      effect.maxChannels = 1;
      effect.inputRate = [](std::string_view) { return speechToTextSampleRate(); };
      effect.settings = {
         model(),
         device(),
         choice("mode", "Mode", "transcribe", {{"transcribe", "Transcribe"}, {"translate", "Translate"}}),
         choice("language", "Source Language", "auto", whisperLanguages()),
         string("initialPrompt", "Initial Prompt"),
         string("hotwords", "Hotwords"),
         boolean("useVad", "Use Voice Activity Detection", ""), // default: on if a VAD model is installed
         numeric(Type::Int, "vadEndSilence", "VAD End Silence", "800", 100, 5000, 100, "ms"),
         numeric(Type::Int, "vadMaxSegment", "VAD Max Segment", "20000", 1000, 30000, 1000, "ms"),
         numeric(Type::Number, "vadThreshold", "VAD Speech/Noise Threshold", "0.6", 0, 1, 0.05)};
#ifndef OPENVINO_GENAI_ENABLE_VAD
      // OpenVINO GenAI's VAD is experimental and not in every GenAI build: the settings stay, but are unavailable.
      for (auto &setting : effect.settings)
      {
         if (setting.id == "useVad" || setting.id.rfind("vad", 0) == 0)
         {
            setting.available = false;
         }
      }
#endif
      effect.check = [](const Resolved &r, const Context &c) -> std::string {
#ifndef OPENVINO_GENAI_ENABLE_VAD
         if (r.flag("useVad"))
         {
            return "Voice Activity Detection isn't available in this build of the extension";
         }
#endif
         if (r.flag("useVad") && installedModels("voice-activity-detection", c.root).empty())
         {
            return "Voice Activity Detection is enabled, but no VAD model is installed";
         }
         return {};
      };
      effect.create = [](const Resolved &r, const Context &c) {
         return createSpeechToTextJob(c.audio, c.root, r.text("model"), r.text("device"), c.cacheFolder, c.cacheEnabled,
                                      r.text("mode"), r.text("language"), r.text("initialPrompt"), r.text("hotwords"),
                                      r.flag("useVad"), r.number("vadEndSilence"), r.number("vadMaxSegment"),
                                      r.number("vadThreshold"));
      };
      effects.push_back(std::move(effect));
   }
   {
      Effect effect;
      effect.id = "text-to-speech";
      effect.title = "Text-to-Speech";
      effect.textInput = true;
      effect.inputRate = [](std::string_view) { return 0.0; };
      Setting voice;
      voice.id = "voice";
      voice.name = "Voice";
      voice.type = Type::Voice;
      Setting channels = numeric(Type::Int, "channels", "Channels", "1", 1, 2, 1);
      channels.ui = false;
      // The text to speak: one block per "text", each starting at the matching "textStart" (seconds).
      Setting textStart = numeric(Type::Number, "textStart", "Text Start", "", 0, 1e9, 1, "s");
      textStart.repeatable = true;
      textStart.ui = false;
      Setting text = string("text", "Text");
      text.repeatable = true;
      effect.settings = {model(),
                         device(),
                         voice,
                         choice("language", "Language", "en-us",
                                {{"en-us", "English (US)"},
                                 {"en-gb", "English (UK)"},
                                 {"es", "Spanish"},
                                 {"fr-fr", "French"},
                                 {"hi", "Hindi"},
                                 {"it", "Italian"},
                                 {"pt-br", "Portuguese (Brazil)"}}),
                         channels,
                         textStart,
                         text};
      effect.check = [](const Resolved &r, const Context &c) -> std::string {
         const auto voices = textToSpeechVoices(c.root, r.text("model"));
         if (std::find(voices.begin(), voices.end(), r.text("voice")) == voices.end())
         {
            return "The selected voice is not installed for this model";
         }
         return {};
      };
      effect.create = [](const Resolved &r, const Context &c) {
         const auto &texts = r.all("text");
         const auto &starts = r.all("textStart");
         if (!starts.empty() && starts.size() != texts.size())
         {
            throw std::invalid_argument("Every text needs a start time");
         }
         std::vector<std::pair<double, std::string>> blocks;
         for (size_t index = 0; index < texts.size(); ++index)
         {
            blocks.emplace_back(starts.empty() ? 0.0 : starts[index].number, texts[index].text);
         }
         if (blocks.empty() || std::all_of(blocks.begin(), blocks.end(), [](const auto &block) {
                return block.second.find_first_not_of(" \t\r\n") == std::string::npos;
             }))
         {
            throw std::invalid_argument("There is no text to speak");
         }
         return createTextToSpeechJob(c.root, r.text("model"), r.text("device"), c.cacheFolder, c.cacheEnabled,
                                      r.text("voice"), r.text("language"), static_cast<uint32_t>(r.number("channels")),
                                      blocks);
      };
      effects.push_back(std::move(effect));
   }
   return effects;
}

const std::vector<Effect> &effects()
{
   static const std::vector<Effect> all = makeEffects();
   return all;
}

const Effect &findEffect(std::string_view id)
{
   for (const auto &effect : effects())
   {
      if (effect.id == id)
      {
         return effect;
      }
   }
   throw std::invalid_argument("Unknown effect");
}

// ---------------------------------------------------------------------------------------------------------------
// Defaults that depend on what is installed

std::vector<std::string> installedTokens(const std::string &effect, const std::string &root)
{
   std::vector<std::string> tokens;
   for (const auto &installed : installedModels(effect, root))
   {
      tokens.emplace_back(installed.definition->token);
   }
   return tokens;
}

std::string dynamicDefault(const Effect &effect, const Setting &setting, const std::string &root)
{
   switch (setting.type)
   {
   case Type::Model:
   {
      const auto tokens = installedTokens(effect.id, root);
      return tokens.empty() ? std::string{} : tokens.front();
   }
   case Type::Device:
      return availableDeviceNames().empty() ? std::string{} : availableDeviceNames().front();
   case Type::Voice:
   {
      try
      {
         const auto models = installedTokens(effect.id, root);
         if (models.empty())
         {
            return {};
         }
         const auto voices = textToSpeechVoices(root, models.front());
         if (std::find(voices.begin(), voices.end(), "af_heart") != voices.end())
         {
            return "af_heart";
         }
         return voices.empty() ? std::string{} : voices.front();
      }
      catch (const std::exception &)
      {
         return {};
      }
   }
   case Type::Bool:
      if (effect.id == "speech-to-text" && setting.id == "useVad")
      {
         if (!setting.available)
         {
            return "false";
         }
         return installedModels("voice-activity-detection", root).empty() ? "false" : "true";
      }
      return setting.defaultValue;
   default:
      return setting.defaultValue;
   }
}

// ---------------------------------------------------------------------------------------------------------------
// Values

struct RawValue
{
   uint32_t type = EXT_VALUE_NONE;
   double number = 0.0;
   bool flag = false;
   std::string text;
};

std::string formatNumber(double value)
{
   char buffer[64];
   std::snprintf(buffer, sizeof(buffer), "%.10g", value);
   return buffer;
}

std::string lowercase(std::string text)
{
   std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
   return text;
}

bool parseNumber(const RawValue &raw, double &out)
{
   if (raw.type == EXT_VALUE_NUMBER)
   {
      out = raw.number;
      return std::isfinite(out);
   }
   if (raw.type == EXT_VALUE_STRING && !raw.text.empty())
   {
      char *end = nullptr;
      out = std::strtod(raw.text.c_str(), &end);
      return end && *end == '\0' && std::isfinite(out);
   }
   return false;
}

bool parseFlag(const RawValue &raw, bool &out)
{
   if (raw.type == EXT_VALUE_BOOL)
   {
      out = raw.flag;
      return true;
   }
   if (raw.type == EXT_VALUE_NUMBER)
   {
      out = raw.number != 0.0;
      return true;
   }
   if (raw.type == EXT_VALUE_STRING)
   {
      const std::string text = lowercase(raw.text);
      if (text == "1" || text == "true" || text == "on" || text == "yes")
      {
         out = true;
         return true;
      }
      if (text == "0" || text == "false" || text == "off" || text == "no")
      {
         out = false;
         return true;
      }
   }
   return false;
}

std::string rangeText(const Setting &s)
{
   return formatNumber(s.min) + " and " + formatNumber(s.max) + (s.unit.empty() ? "" : " " + s.unit);
}

// Converts one given value to the type of its setting and checks it. Returns what is wrong, or "".
std::string convert(const Effect &effect, const Setting &setting, const RawValue &raw, const Context &context, Value &out)
{
   switch (setting.type)
   {
   case Type::Bool:
      if (!parseFlag(raw, out.flag))
      {
         return setting.name + " must be on or off";
      }
      return {};
   case Type::Int:
   case Type::Number:
   {
      if (!parseNumber(raw, out.number))
      {
         return setting.name + " must be a number";
      }
      if (setting.type == Type::Int && std::trunc(out.number) != out.number)
      {
         return setting.name + " must be an integer between " + rangeText(setting);
      }
      if (setting.hasRange && (out.number < setting.min || out.number > setting.max))
      {
         return setting.name + " must be " + (setting.type == Type::Int ? "an integer " : "") + "between " +
                rangeText(setting);
      }
      return {};
   }
   default:
      break;
   }
   // Everything else is text.
   if (raw.type == EXT_VALUE_NUMBER)
   {
      out.text = formatNumber(raw.number);
   }
   else if (raw.type == EXT_VALUE_STRING)
   {
      out.text = raw.text;
   }
   else if (raw.type == EXT_VALUE_BOOL)
   {
      out.text = raw.flag ? "true" : "false";
   }
   else
   {
      return setting.name + " must be text";
   }
   switch (setting.type)
   {
   case Type::Model:
   {
      const auto tokens = installedTokens(effect.id, context.root);
      if (std::find(tokens.begin(), tokens.end(), out.text) == tokens.end())
      {
         return "The selected model is not installed";
      }
      return {};
   }
   case Type::Device:
   {
      const auto &devices = availableDeviceNames();
      if (std::find(devices.begin(), devices.end(), out.text) == devices.end())
      {
         return "The selected OpenVINO device is not available";
      }
      return {};
   }
   case Type::Choice:
      if (std::none_of(setting.choices.begin(), setting.choices.end(),
                       [&](const Choice &c) { return c.token == out.text; }))
      {
         return "The selected " + lowercase(setting.name) + " is invalid";
      }
      return {};
   default:
      return {};
   }
}

// Gives every setting its value: the one that was given, or the default. Returns what is wrong, or "".
std::string resolve(const Effect &effect, const std::map<std::string, std::vector<RawValue>> &given, const Context &context,
                    Resolved &resolved)
{
   for (const auto &entry : given)
   {
      if (std::none_of(effect.settings.begin(), effect.settings.end(),
                       [&](const Setting &s) { return s.id == entry.first; }))
      {
         return "'" + entry.first + "' is not a setting of " + effect.title;
      }
   }
   for (const auto &setting : effect.settings)
   {
      std::vector<Value> values;
      const auto found = given.find(setting.id);
      if (found != given.end())
      {
         if (found->second.size() > 1 && !setting.repeatable)
         {
            return setting.name + " was given more than once";
         }
         for (const auto &raw : found->second)
         {
            Value value;
            if (const std::string error = convert(effect, setting, raw, context, value); !error.empty())
            {
               return error;
            }
            values.push_back(std::move(value));
         }
      }
      else if (!setting.repeatable)
      {
         const std::string text = dynamicDefault(effect, setting, context.root);
         if (text.empty() && (setting.type == Type::Model || setting.type == Type::Device || setting.type == Type::Voice))
         {
            return setting.type == Type::Model ? "No " + effect.title + " models are installed"
                   : setting.type == Type::Device ? "No OpenVINO inference devices are available"
                                                  : "No Text-to-Speech voices are installed";
         }
         RawValue raw;
         raw.type = EXT_VALUE_STRING;
         raw.text = text;
         Value value;
         if (const std::string error = convert(effect, setting, raw, context, value); !error.empty())
         {
            return error;
         }
         values.push_back(std::move(value));
      }
      resolved.values()[setting.id] = std::move(values);
   }
   return effect.check ? effect.check(resolved, context) : std::string{};
}

// Reads "name, value, name, value, ..." from args[first...].
void readPairs(const ext_value *args, uint32_t count, uint32_t first, std::map<std::string, std::vector<RawValue>> &given,
               Context &context)
{
   if ((count - first) % 2 != 0)
   {
      throw std::invalid_argument("Settings must be given as name and value pairs");
   }
   for (uint32_t index = first; index < count; index += 2)
   {
      const std::string name(stringArgument(args, count, index));
      const ext_value &value = args[index + 1];
      if (name == "input")
      {
         context.audio = nativeObject<NativeAudio>(argument(args, count, index + 1, EXT_VALUE_OBJECT).as_object,
                                                   NativeObject::Kind::Audio)
                            .data();
         continue;
      }
      RawValue raw;
      raw.type = value.type;
      switch (value.type)
      {
      case EXT_VALUE_BOOL: raw.flag = value.as_bool; break;
      case EXT_VALUE_NUMBER: raw.number = value.as_number; break;
      case EXT_VALUE_STRING: raw.text = value.as_string ? value.as_string : ""; break;
      default: throw std::invalid_argument("The value of '" + name + "' has an unsupported type");
      }
      if (name == "cacheFolder" || name == "cacheEnabled")
      {
         if (name == "cacheFolder" && raw.type == EXT_VALUE_STRING)
         {
            context.cacheFolder = raw.text;
         }
         else if (name == "cacheEnabled" && parseFlag(raw, context.cacheEnabled))
         {
         }
         else
         {
            throw std::invalid_argument("'" + name + "' has the wrong type");
         }
         continue;
      }
      given[name].push_back(std::move(raw));
   }
}

// ---------------------------------------------------------------------------------------------------------------
// Describing

std::string jsonString(const std::string &text)
{
   std::string result = "\"";
   for (const char raw : text)
   {
      const auto c = static_cast<unsigned char>(raw);
      switch (c)
      {
      case '"': result += "\\\""; break;
      case '\\': result += "\\\\"; break;
      case '\n': result += "\\n"; break;
      case '\r': result += "\\r"; break;
      case '\t': result += "\\t"; break;
      default:
         if (c < 0x20)
         {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
            result += buffer;
         }
         else
         {
            result.push_back(raw);
         }
      }
   }
   return result + "\"";
}

const char *typeName(Type type)
{
   switch (type)
   {
   case Type::Model: return "model";
   case Type::Device: return "device";
   case Type::Voice: return "voice";
   case Type::Choice: return "choice";
   case Type::Bool: return "bool";
   case Type::Int: return "int";
   case Type::Number: return "number";
   case Type::String: return "string";
   }
   return "string";
}

std::string defaultJson(const Setting &setting, const std::string &text)
{
   switch (setting.type)
   {
   case Type::Bool: return text == "true" ? "true" : "false";
   case Type::Int:
   case Type::Number: return text.empty() ? "null" : text;
   default: return jsonString(text);
   }
}

std::string describeJson(const std::string &root)
{
   std::string json = "{\"effects\":[";
   bool firstEffect = true;
   for (const auto &effect : effects())
   {
      json += std::string(firstEffect ? "" : ",") + "{\"id\":" + jsonString(effect.id) +
              ",\"title\":" + jsonString(effect.title) + ",\"input\":{\"kind\":" +
              jsonString(effect.textInput ? "text" : "audio") + ",\"maxChannels\":" + std::to_string(effect.maxChannels) +
              ",\"channels\":" + std::to_string(effect.channels) + "},\"settings\":[";
      firstEffect = false;
      bool firstSetting = true;
      for (const auto &setting : effect.settings)
      {
         json += std::string(firstSetting ? "" : ",") + "{\"id\":" + jsonString(setting.id) +
                 ",\"name\":" + jsonString(setting.name) + ",\"type\":" + jsonString(typeName(setting.type)) +
                 ",\"default\":" + defaultJson(setting, setting.repeatable ? std::string{} : dynamicDefault(effect, setting, root)) +
                 ",\"ui\":" + (setting.ui ? "true" : "false") +
                 ",\"available\":" + (setting.available ? "true" : "false") + ",\"repeatable\":" + (setting.repeatable ? "true" : "false");
         firstSetting = false;
         if (setting.hasRange)
         {
            json += ",\"min\":" + formatNumber(setting.min) + ",\"max\":" + formatNumber(setting.max) +
                    ",\"step\":" + formatNumber(setting.step);
         }
         if (!setting.unit.empty())
         {
            json += ",\"unit\":" + jsonString(setting.unit);
         }
         if (setting.type == Type::Choice)
         {
            json += ",\"choices\":[";
            for (size_t index = 0; index < setting.choices.size(); ++index)
            {
               json += std::string(index ? "," : "") + "{\"token\":" + jsonString(setting.choices[index].token) +
                       ",\"name\":" + jsonString(setting.choices[index].name) + "}";
            }
            json += "]";
         }
         json += "}";
      }
      json += "]}";
   }
   return json + "]}";
}
} // namespace

int32_t dispatchEffects(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (call == "effects.describe")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnString(result, describeJson(std::string(stringArgument(args, count, 0))));
      return EXT_STATUS_OK;
   }
   if (call == "effects.inputRate")
   {
      if (count != 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnNumber(result, findEffect(stringArgument(args, count, 0)).inputRate(stringArgument(args, count, 1)));
      return EXT_STATUS_OK;
   }
   if (call == "effects.validate" || call == "effects.start")
   {
      if (count < 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const Effect &effect = findEffect(stringArgument(args, count, 0));
      Context context;
      context.root = std::string(stringArgument(args, count, 1));
      std::map<std::string, std::vector<RawValue>> given;
      readPairs(args, count, 2, given, context);
      Resolved resolved;
      const std::string error = resolve(effect, given, context, resolved);
      if (call == "effects.validate")
      {
         returnString(result, error);
         return EXT_STATUS_OK;
      }
      if (!error.empty())
      {
         throw std::invalid_argument(error);
      }
      if (!effect.textInput && !context.audio)
      {
         throw std::invalid_argument("The effect needs input audio");
      }
      returnObject(result, effect.create(resolved, context));
      return EXT_STATUS_OK;
   }
   return EXT_STATUS_UNKNOWN_CALL;
}
} // namespace openvino_audacity
