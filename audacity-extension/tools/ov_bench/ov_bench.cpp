// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// ov_bench: runs the OpenVINO AI effects from the command line, without Audacity.
//
// It loads the extension's native library (openvino_ai_effects) and makes the same calls, with the same arguments,
// that the extension's JavaScript makes (see audacity-extension/js/*.js), so what is measured is what ships. Give it
// an effect and a folder of input files, and it runs every input through every selected model and device, writes the
// results, and reports the timings.
//
//   ov_bench --list                                        devices, effects, their settings and models
//   ov_bench --effect music-separation --input wavs/ --model all --device GPU,CPU --out results
//   ov_bench --effect speech-to-text --input talk.wav --model all --set language=en --set useVad=0
//   ov_bench --effect super-resolution --input a.wav --vary steps=20,50 --repeat 3
//
// Run with --help for all options. Accuracy is not measured here; the outputs are written so that something else can.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <dlfcn.h>
#endif

#include "extension_api.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace
{
double millisecondsSince(Clock::time_point start)
{
   return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::vector<std::string> split(const std::string &text, char separator)
{
   std::vector<std::string> parts;
   std::string current;
   std::istringstream stream(text);
   while (std::getline(stream, current, separator))
   {
      parts.push_back(current);
   }
   return parts;
}

std::string lowerCase(std::string text)
{
   std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
   return text;
}

std::string utf8(const fs::path &path)
{
   const auto text = path.u8string();
   return std::string(text.begin(), text.end());
}

fs::path fromUtf8(const std::string &text)
{
   return fs::u8path(text);
}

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

std::string number(double value)
{
   char buffer[64];
   std::snprintf(buffer, sizeof(buffer), "%.4f", value);
   return buffer;
}

// ---------------------------------------------------------------------------------------------------------------
// Audio files

struct Audio
{
   double sampleRate = 0;
   std::vector<std::vector<float>> channels;

   size_t frames() const { return channels.empty() ? 0 : channels[0].size(); }
   double seconds() const { return sampleRate > 0 ? static_cast<double>(frames()) / sampleRate : 0.0; }
};

std::uint32_t le32(const unsigned char *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<std::uint32_t>(p[3]) << 24); }
std::uint16_t le16(const unsigned char *p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }

Audio readWav(const fs::path &path)
{
   std::ifstream file(path, std::ios::binary);
   if (!file)
   {
      throw std::runtime_error("Cannot open " + utf8(path));
   }
   std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
   if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0)
   {
      throw std::runtime_error(utf8(path) + " is not a WAV file");
   }
   unsigned format = 0, channels = 0, bits = 0;
   std::uint32_t rate = 0;
   const unsigned char *data = nullptr;
   size_t dataSize = 0;
   for (size_t pos = 12; pos + 8 <= bytes.size();)
   {
      const std::uint32_t size = le32(&bytes[pos + 4]);
      const unsigned char *body = &bytes[pos + 8];
      const size_t available = std::min<size_t>(size, bytes.size() - (pos + 8));
      if (std::memcmp(&bytes[pos], "fmt ", 4) == 0 && available >= 16)
      {
         format = le16(body);
         channels = le16(body + 2);
         rate = le32(body + 4);
         bits = le16(body + 14);
         if (format == 0xFFFE && available >= 26)
         {
            format = le16(body + 24); // the sub format
         }
      }
      else if (std::memcmp(&bytes[pos], "data", 4) == 0)
      {
         data = body;
         dataSize = available;
      }
      pos += 8 + size + (size & 1);
   }
   if (!data || channels == 0 || rate == 0)
   {
      throw std::runtime_error(utf8(path) + " has no audio data");
   }
   const unsigned bytesPerSample = bits / 8;
   const bool isFloat = format == 3;
   if (!(format == 1 || format == 3) || bytesPerSample == 0 ||
       (isFloat && bits != 32 && bits != 64) || (!isFloat && bits != 8 && bits != 16 && bits != 24 && bits != 32))
   {
      throw std::runtime_error(utf8(path) + ": unsupported WAV format (format " + std::to_string(format) + ", " +
                               std::to_string(bits) + " bits)");
   }
   Audio audio;
   audio.sampleRate = rate;
   audio.channels.resize(channels);
   const size_t frames = dataSize / (static_cast<size_t>(channels) * bytesPerSample);
   for (auto &channel : audio.channels)
   {
      channel.resize(frames);
   }
   for (size_t frame = 0; frame < frames; ++frame)
   {
      for (unsigned channel = 0; channel < channels; ++channel)
      {
         const unsigned char *p = data + (frame * channels + channel) * bytesPerSample;
         float value;
         if (isFloat)
         {
            if (bits == 32) { float f; std::memcpy(&f, p, 4); value = f; }
            else { double d; std::memcpy(&d, p, 8); value = static_cast<float>(d); }
         }
         else if (bits == 8) value = (static_cast<int>(p[0]) - 128) / 128.0f;
         else if (bits == 16) value = static_cast<std::int16_t>(le16(p)) / 32768.0f;
         else if (bits == 24) value = (static_cast<std::int32_t>((p[0] << 8) | (p[1] << 16) | (static_cast<std::uint32_t>(p[2]) << 24)) >> 8) / 8388608.0f;
         else value = static_cast<std::int32_t>(le32(p)) / 2147483648.0f;
         audio.channels[channel][frame] = value;
      }
   }
   return audio;
}

void writeWav(const fs::path &path, const Audio &audio)
{
   fs::create_directories(path.parent_path());
   std::ofstream file(path, std::ios::binary | std::ios::trunc);
   if (!file)
   {
      throw std::runtime_error("Cannot write " + utf8(path));
   }
   const std::uint32_t channels = static_cast<std::uint32_t>(audio.channels.size());
   const std::uint32_t frames = static_cast<std::uint32_t>(audio.frames());
   const std::uint32_t dataBytes = frames * channels * 4;
   auto put32 = [&](std::uint32_t v) { file.write(reinterpret_cast<const char *>(&v), 4); };
   auto put16 = [&](std::uint16_t v) { file.write(reinterpret_cast<const char *>(&v), 2); };
   file.write("RIFF", 4); put32(36 + dataBytes); file.write("WAVE", 4);
   file.write("fmt ", 4); put32(16); put16(3); put16(static_cast<std::uint16_t>(channels));
   put32(static_cast<std::uint32_t>(audio.sampleRate)); put32(static_cast<std::uint32_t>(audio.sampleRate) * channels * 4);
   put16(static_cast<std::uint16_t>(channels * 4)); put16(32);
   file.write("data", 4); put32(dataBytes);
   for (std::uint32_t frame = 0; frame < frames; ++frame)
   {
      for (std::uint32_t channel = 0; channel < channels; ++channel)
      {
         file.write(reinterpret_cast<const char *>(&audio.channels[channel][frame]), 4);
      }
   }
}

// Windowed-sinc resampling. Quality is plenty for feeding the models; the same input gets the same samples on every run.
std::vector<float> resampleChannel(const std::vector<float> &input, double from, double to)
{
   if (from == to || input.empty())
   {
      return input;
   }
   const double ratio = to / from;
   const double scale = std::min(1.0, ratio);
   const double half = 16.0 / scale;
   constexpr int resolution = 256;
   const int tableSize = static_cast<int>(half * resolution) + 2;
   const double pi = 3.14159265358979323846;
   std::vector<float> kernel(static_cast<size_t>(tableSize));
   for (int i = 0; i < tableSize; ++i)
   {
      const double x = static_cast<double>(i) / resolution; // distance from the centre, in input samples
      const double window = x >= half ? 0.0 : 0.5 + 0.5 * std::cos(pi * x / half);
      const double a = pi * x * scale;
      kernel[static_cast<size_t>(i)] = static_cast<float>((a == 0 ? 1.0 : std::sin(a) / a) * scale * window);
   }
   const size_t outputSize = static_cast<size_t>(std::floor(static_cast<double>(input.size()) * ratio));
   std::vector<float> output(outputSize);
   for (size_t n = 0; n < outputSize; ++n)
   {
      const double t = static_cast<double>(n) / ratio;
      const long first = static_cast<long>(std::floor(t - half)) + 1;
      const long last = static_cast<long>(std::floor(t + half));
      double sum = 0;
      for (long j = std::max(first, 0L); j <= std::min(last, static_cast<long>(input.size()) - 1); ++j)
      {
         const double position = std::fabs(t - static_cast<double>(j)) * resolution;
         const size_t index = static_cast<size_t>(position);
         const double fraction = position - static_cast<double>(index);
         if (index + 1 < kernel.size())
         {
            sum += input[static_cast<size_t>(j)] * (kernel[index] * (1.0 - fraction) + kernel[index + 1] * fraction);
         }
      }
      output[n] = static_cast<float>(sum);
   }
   return output;
}

// Brings an input file to what an effect gets from Audacity: a given rate and number of channels.
Audio prepareAudio(const Audio &source, double rate, size_t channels)
{
   Audio result;
   result.sampleRate = rate;
   for (size_t channel = 0; channel < channels; ++channel)
   {
      if (channels == 1 && source.channels.size() > 1)
      {
         std::vector<float> mix(source.frames(), 0.0f);
         for (const auto &input : source.channels)
         {
            for (size_t i = 0; i < mix.size(); ++i)
            {
               mix[i] += input[i] / static_cast<float>(source.channels.size());
            }
         }
         result.channels.push_back(resampleChannel(mix, source.sampleRate, rate));
      }
      else
      {
         result.channels.push_back(resampleChannel(source.channels[std::min(channel, source.channels.size() - 1)],
                                                   source.sampleRate, rate));
      }
   }
   return result;
}

// ---------------------------------------------------------------------------------------------------------------
// The native library

struct CallResult
{
   int32_t status = EXT_STATUS_OK;
   ext_value value{};
   std::string text; // copy of a string result
};

class Arguments
{
 public:
   Arguments &add(double v) { ext_value e{}; e.type = EXT_VALUE_NUMBER; e.as_number = v; mValues.push_back(e); return *this; }
   Arguments &add(int v) { return add(static_cast<double>(v)); }
   Arguments &add(size_t v) { return add(static_cast<double>(v)); }
   Arguments &add(bool v) { ext_value e{}; e.type = EXT_VALUE_BOOL; e.as_bool = v; mValues.push_back(e); return *this; }
   Arguments &add(const std::string &v)
   {
      mStrings.push_back(v);
      ext_value e{}; e.type = EXT_VALUE_STRING; e.as_string = mStrings.back().c_str(); mValues.push_back(e);
      return *this;
   }
   Arguments &add(const char *v) { return add(std::string(v)); }
   Arguments &object(void *v) { ext_value e{}; e.type = EXT_VALUE_OBJECT; e.as_object = v; mValues.push_back(e); return *this; }
   Arguments &buffer(void *data, size_t bytes)
   {
      ext_value e{}; e.type = EXT_VALUE_BUFFER; e.as_buffer.data = data; e.as_buffer.size = bytes; mValues.push_back(e);
      return *this;
   }
   const ext_value *data() const { return mValues.data(); }
   uint32_t count() const { return static_cast<uint32_t>(mValues.size()); }

 private:
   std::vector<ext_value> mValues;
   std::deque<std::string> mStrings;
};

class Library
{
 public:
   explicit Library(const fs::path &path)
   {
#ifdef _WIN32
      const fs::path directory = path.parent_path();
      SetDllDirectoryW(directory.c_str());
      mHandle = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
      if (!mHandle)
      {
         throw std::runtime_error("Cannot load " + utf8(path) + " (error " + std::to_string(GetLastError()) +
                                  "). Its OpenVINO and Torch DLLs must be next to it.");
      }
      mDispatch = reinterpret_cast<Dispatch>(GetProcAddress(static_cast<HMODULE>(mHandle), "extension_dispatch_v0"));
#else
      mHandle = dlopen(path.c_str(), RTLD_NOW);
      if (!mHandle)
      {
         throw std::runtime_error(std::string("Cannot load ") + utf8(path) + ": " + dlerror());
      }
      mDispatch = reinterpret_cast<Dispatch>(dlsym(mHandle, "extension_dispatch_v0"));
#endif
      if (!mDispatch)
      {
         throw std::runtime_error(utf8(path) + " has no extension_dispatch_v0");
      }
   }

   // Throws, with the library's message, unless the call succeeds.
   CallResult call(const char *name, const Arguments &args)
   {
      CallResult result;
      result.status = mDispatch(name, args.data(), args.count(), &result.value);
      if (result.value.type == EXT_VALUE_STRING && result.value.as_string)
      {
         result.text = result.value.as_string;
      }
      if (result.status != EXT_STATUS_OK)
      {
         throw std::runtime_error(std::string(name) + ": " + (result.text.empty() ? "status " + std::to_string(result.status) : result.text));
      }
      return result;
   }
   double numberCall(const char *name, const Arguments &args) { return call(name, args).value.as_number; }
   std::string stringCall(const char *name, const Arguments &args) { return call(name, args).text; }
   void destroy(void *object) { call("object.destroy", Arguments().object(object)); }

 private:
   using Dispatch = int32_t (*)(const char *, const ext_value *, uint32_t, ext_value *);
   void *mHandle = nullptr;
   Dispatch mDispatch = nullptr;
};

// A native audio object, destroyed when it goes out of scope.
class NativeAudioHandle
{
 public:
   NativeAudioHandle(Library &library, void *object) : mLibrary(library), mObject(object) {}
   NativeAudioHandle(const NativeAudioHandle &) = delete;
   ~NativeAudioHandle() { if (mObject) { try { mLibrary.destroy(mObject); } catch (...) {} } }
   void *get() const { return mObject; }

 private:
   Library &mLibrary;
   void *mObject;
};

void *makeNativeAudio(Library &library, const Audio &audio)
{
   void *object = library.call("audio.create", Arguments().add(audio.channels.size()).add(audio.sampleRate)).value.as_object;
   try
   {
      constexpr size_t chunk = 1 << 18;
      for (size_t offset = 0; offset < audio.frames(); offset += chunk)
      {
         const size_t count = std::min(chunk, audio.frames() - offset);
         Arguments args;
         args.object(object);
         for (const auto &channel : audio.channels)
         {
            args.buffer(const_cast<float *>(channel.data()) + offset, count * sizeof(float));
         }
         library.call("audio.append", args);
      }
   }
   catch (...)
   {
      library.destroy(object);
      throw;
   }
   return object;
}

Audio readNativeAudio(Library &library, void *object)
{
   Audio audio;
   const size_t channels = static_cast<size_t>(library.numberCall("audio.channelCount", Arguments().object(object)));
   audio.sampleRate = library.numberCall("audio.sampleRate", Arguments().object(object));
   const size_t frames = static_cast<size_t>(library.numberCall("audio.sampleCount", Arguments().object(object)));
   audio.channels.assign(channels, std::vector<float>(frames));
   Arguments args;
   args.object(object).add(0);
   for (auto &channel : audio.channels)
   {
      args.buffer(channel.data(), frames * sizeof(float));
   }
   library.call("audio.read", args);
   return audio;
}


// ---------------------------------------------------------------------------------------------------------------
// What the effects are: asked from the native library (effects.describe), so nothing here repeats their settings.

using Settings = std::map<std::string, std::string>;

struct Json
{
   enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
   bool boolean = false;
   double number = 0;
   std::string text;
   std::vector<Json> items;
   std::vector<std::pair<std::string, Json>> members;

   const Json *find(const std::string &key) const
   {
      for (const auto &member : members) if (member.first == key) return &member.second;
      return nullptr;
   }
   std::string str(const std::string &key, const std::string &fallback = {}) const
   {
      const Json *value = find(key);
      return value && value->kind == Kind::String ? value->text : fallback;
   }
   double num(const std::string &key, double fallback = 0) const
   {
      const Json *value = find(key);
      return value && value->kind == Kind::Number ? value->number : fallback;
   }
   bool flag(const std::string &key, bool fallback = false) const
   {
      const Json *value = find(key);
      return value && value->kind == Kind::Bool ? value->boolean : fallback;
   }
   // A value as the text a user would type.
   std::string display() const
   {
      switch (kind)
      {
      case Kind::Bool: return boolean ? "true" : "false";
      case Kind::Number: { char b[64]; std::snprintf(b, sizeof(b), "%.10g", number); return b; }
      case Kind::String: return text;
      default: return {};
      }
   }
};

class JsonReader
{
 public:
   explicit JsonReader(const std::string &text) : mText(text) {}
   Json read()
   {
      Json value = parse();
      skip();
      if (mPos != mText.size()) fail("unexpected text after the value");
      return value;
   }

 private:
   [[noreturn]] void fail(const std::string &what) const { throw std::runtime_error("Bad JSON from the library: " + what); }
   void skip() { while (mPos < mText.size() && std::isspace(static_cast<unsigned char>(mText[mPos]))) ++mPos; }
   char peek() { skip(); if (mPos >= mText.size()) fail("unexpected end"); return mText[mPos]; }
   void expect(char c) { if (peek() != c) fail(std::string("expected '") + c + "'"); ++mPos; }
   bool literal(const char *word)
   {
      const size_t length = std::strlen(word);
      if (mText.compare(mPos, length, word) == 0) { mPos += length; return true; }
      return false;
   }
   std::string parseString()
   {
      expect('"');
      std::string result;
      while (mPos < mText.size() && mText[mPos] != '"')
      {
         char c = mText[mPos++];
         if (c != '\\') { result.push_back(c); continue; }
         if (mPos >= mText.size()) fail("bad escape");
         const char e = mText[mPos++];
         switch (e)
         {
         case 'n': result.push_back('\n'); break;
         case 't': result.push_back('\t'); break;
         case 'r': result.push_back('\r'); break;
         case 'b': result.push_back('\b'); break;
         case 'f': result.push_back('\f'); break;
         case 'u':
         {
            if (mPos + 4 > mText.size()) fail("bad \\u escape");
            unsigned code = static_cast<unsigned>(std::strtoul(mText.substr(mPos, 4).c_str(), nullptr, 16));
            mPos += 4;
            if (code < 0x80) result.push_back(static_cast<char>(code));
            else if (code < 0x800) { result.push_back(static_cast<char>(0xC0 | (code >> 6))); result.push_back(static_cast<char>(0x80 | (code & 0x3F))); }
            else { result.push_back(static_cast<char>(0xE0 | (code >> 12))); result.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F))); result.push_back(static_cast<char>(0x80 | (code & 0x3F))); }
            break;
         }
         default: result.push_back(e);
         }
      }
      expect('"');
      return result;
   }
   Json parse()
   {
      Json value;
      const char c = peek();
      if (c == '{')
      {
         ++mPos; value.kind = Json::Kind::Object;
         if (peek() == '}') { ++mPos; return value; }
         for (;;)
         {
            std::string key = parseString();
            expect(':');
            value.members.emplace_back(std::move(key), parse());
            if (peek() == ',') { ++mPos; continue; }
            expect('}');
            return value;
         }
      }
      if (c == '[')
      {
         ++mPos; value.kind = Json::Kind::Array;
         if (peek() == ']') { ++mPos; return value; }
         for (;;)
         {
            value.items.push_back(parse());
            if (peek() == ',') { ++mPos; continue; }
            expect(']');
            return value;
         }
      }
      if (c == '"') { value.kind = Json::Kind::String; value.text = parseString(); return value; }
      if (literal("true")) { value.kind = Json::Kind::Bool; value.boolean = true; return value; }
      if (literal("false")) { value.kind = Json::Kind::Bool; return value; }
      if (literal("null")) return value;
      char *end = nullptr;
      value.number = std::strtod(mText.c_str() + mPos, &end);
      if (end == mText.c_str() + mPos) fail("unexpected character");
      mPos = static_cast<size_t>(end - mText.c_str());
      value.kind = Json::Kind::Number;
      return value;
   }

   const std::string &mText;
   size_t mPos = 0;
};

struct SettingInfo
{
   std::string id, name, type, defaultText, unit;
   bool hasRange = false, ui = true, repeatable = false;
   double min = 0, max = 0;
   std::vector<std::pair<std::string, std::string>> choices; // token, name
};

struct EffectInfo
{
   std::string id, title;
   bool textInput = false;
   size_t maxChannels = 2, channels = 0;
   std::vector<SettingInfo> settings;

   const SettingInfo *setting(const std::string &settingId) const
   {
      for (const auto &s : settings) if (s.id == settingId) return &s;
      return nullptr;
   }
};

std::vector<EffectInfo> describeEffects(Library &library, const std::string &modelRoot)
{
   const std::string text = library.stringCall("effects.describe", Arguments().add(modelRoot));
   const Json root = JsonReader(text).read();
   std::vector<EffectInfo> effects;
   for (const Json &e : root.find("effects")->items)
   {
      EffectInfo effect;
      effect.id = e.str("id");
      effect.title = e.str("title");
      const Json &input = *e.find("input");
      effect.textInput = input.str("kind") == "text";
      effect.maxChannels = static_cast<size_t>(input.num("maxChannels", 2));
      effect.channels = static_cast<size_t>(input.num("channels", 0));
      for (const Json &s : e.find("settings")->items)
      {
         SettingInfo info;
         info.id = s.str("id");
         info.name = s.str("name");
         info.type = s.str("type");
         if (const Json *d = s.find("default")) info.defaultText = d->display();
         info.unit = s.str("unit");
         info.ui = s.flag("ui", true);
         info.repeatable = s.flag("repeatable");
         if (s.find("min")) { info.hasRange = true; info.min = s.num("min"); info.max = s.num("max"); }
         if (const Json *c = s.find("choices"))
            for (const Json &choice : c->items) info.choices.emplace_back(choice.str("token"), choice.str("name"));
         effect.settings.push_back(std::move(info));
      }
      effects.push_back(std::move(effect));
   }
   return effects;
}

std::string loadText(const fs::path &path)
{
   std::ifstream file(path, std::ios::binary);
   std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
   if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB &&
       static_cast<unsigned char>(text[2]) == 0xBF)
   {
      text.erase(0, 3);
   }
   return text;
}

// A text file is one block of text, or several: a line with only "---" starts the next block (spoken right after the
// previous one), and a line with only "===" starts the next group, which is a separate output (like another label track).
// Without those lines, the whole file is one block.
void addTextBlocks(Arguments &args, const std::string &text)
{
   std::vector<std::pair<size_t, std::string>> blocks; // group, text
   size_t group = 0;
   std::string current;
   auto flush = [&] {
      blocks.emplace_back(group, current);
      current.clear();
   };
   std::istringstream lines(text);
   std::string line;
   bool grouped = false;
   while (std::getline(lines, line))
   {
      std::string trimmed = line;
      while (!trimmed.empty() && (trimmed.back() == '\r' || trimmed.back() == ' ' || trimmed.back() == '\t')) trimmed.pop_back();
      if (trimmed == "---")
      {
         flush();
      }
      else if (trimmed == "===")
      {
         flush();
         ++group;
         grouped = true;
      }
      else
      {
         current += line + "\n";
      }
   }
   flush();
   if (blocks.size() == 1)
   {
      args.add("textStart").add(0.0).add("text").add(text);
      return;
   }
   for (const auto &block : blocks)
   {
      if (block.second.find_first_not_of(" \t\r\n") == std::string::npos) continue;
      if (grouped) args.add("textGroup").add(static_cast<double>(block.first));
      args.add("textStart").add(0.0).add("text").add(block.second);
   }
}

// ---------------------------------------------------------------------------------------------------------------
// Running

struct RunRecord
{
   std::string effect, input, model, device;
   Settings settings; // only the ones that were set or varied
   int repeat = 0;
   bool ok = false;
   std::string error;
   double createMs = 0, firstProgressMs = 0, runMs = 0;
   // The model loads (reading and compiling the models for the devices) that the run did, and their sum: the part of runMs
   // that is not inference. 'loadsKnown' is false when the library doesn't report them (an older one).
   std::vector<std::pair<std::string, double>> loads;
   double loadMs = 0;
   bool loadsKnown = false;
   double inputSeconds = 0, outputSeconds = 0;
   double peakMemoryMb = 0;
   std::vector<std::string> outputs;
   std::string transcriptPreview;
};

double peakMemoryMb()
{
#ifdef _WIN32
   PROCESS_MEMORY_COUNTERS counters{};
   if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
   {
      return static_cast<double>(counters.PeakWorkingSetSize) / (1024.0 * 1024.0);
   }
#endif
   return 0;
}

std::string safeName(std::string text)
{
   for (char &c : text)
   {
      if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.' || c == '='))
      {
         c = '_';
      }
   }
   return text;
}

struct Options
{
   fs::path library, out = "ov_bench_results";
   std::string modelRoot, cacheFolder;
   bool cacheEnabled = false;
   std::string effect;
   std::vector<fs::path> inputs;
   std::vector<std::string> models, devices;
   Settings settings;
   std::vector<std::pair<std::string, std::vector<std::string>>> vary;
   int repeat = 1;
   bool list = false, describe = false, recursive = false, keepGoing = true, saveOutputs = true, catalog = false;
   std::vector<std::string> install; // model tokens to install with the Model Manager's downloader
};

// A user may type a Whisper language as "en"; the setting's choices have it as "<|en|>".
std::string asChoice(const SettingInfo &setting, const std::string &value)
{
   if (setting.type != "choice") return value;
   for (const auto &choice : setting.choices) if (choice.first == value) return value;
   for (const auto &choice : setting.choices) if (choice.first == "<|" + value + "|>") return choice.first;
   return value;
}

void runOne(Library &library, const Options &options, const EffectInfo &effect, const fs::path &input,
            const std::string &model, const std::string &device, const Settings &settings, int repeat, RunRecord &record,
            const std::string &tag)
{
   void *job = nullptr;
   const auto createStart = Clock::now();
   try
   {
      // The same call the extension's JavaScript makes: the settings by name.
      Arguments args;
      args.add(effect.id).add(options.modelRoot);
      args.add("cacheFolder").add(options.cacheFolder).add("cacheEnabled").add(options.cacheEnabled);
      args.add("model").add(model);
      for (const auto &setting : effect.settings)
      {
         if (setting.type == "device" && !settings.count(setting.id)) args.add(setting.id).add(device);
      }
      for (const auto &pair : settings)
      {
         const SettingInfo *info = effect.setting(pair.first);
         args.add(pair.first).add(info ? asChoice(*info, pair.second) : pair.second);
      }
      std::unique_ptr<NativeAudioHandle> audio;
      if (effect.textInput)
      {
         addTextBlocks(args, loadText(input));
      }
      else
      {
         const double rate = library.numberCall("effects.inputRate", Arguments().add(effect.id).add(model));
         const Audio file = readWav(input);
         const size_t channels = effect.channels ? effect.channels : std::min(file.channels.size(), effect.maxChannels);
         const Audio prepared = prepareAudio(file, rate, channels);
         record.inputSeconds = prepared.seconds();
         audio = std::make_unique<NativeAudioHandle>(library, makeNativeAudio(library, prepared));
         args.add("input").object(audio->get());
      }
      job = library.call("effects.start", args).value.as_object;
      record.createMs = millisecondsSince(createStart);

      // job.run blocks; run it on another thread and watch the progress here, like the extension's host does.
      std::atomic<bool> done{false};
      std::string runError;
      const auto runStart = Clock::now();
      std::thread worker([&] {
         try { library.call("job.run", Arguments().object(job)); }
         catch (const std::exception &error) { runError = error.what(); }
         done = true;
      });
      double lastShown = -1;
      while (!done)
      {
         std::this_thread::sleep_for(std::chrono::milliseconds(25));
         const double progress = library.numberCall("job.progress", Arguments().object(job));
         if (progress > 0 && record.firstProgressMs == 0)
         {
            record.firstProgressMs = millisecondsSince(runStart);
         }
         if (progress - lastShown >= 0.05 || (progress >= 1.0 && lastShown < 1.0))
         {
            lastShown = progress;
            std::fprintf(stderr, "\r    %3.0f%%", progress * 100.0);
         }
      }
      worker.join();
      record.runMs = millisecondsSince(runStart);
      try
      {
         const size_t loadCount = static_cast<size_t>(library.numberCall("job.loadCount", Arguments().object(job)));
         for (size_t index = 0; index < loadCount; ++index)
         {
            const std::string name = library.stringCall("job.loadName", Arguments().object(job).add(index));
            const double ms = library.numberCall("job.loadMs", Arguments().object(job).add(index));
            record.loads.emplace_back(name, ms);
            record.loadMs += ms;
         }
         record.loadsKnown = true;
      }
      catch (const std::exception &)
      {
         // a library without job.loadCount: no breakdown
      }
      std::fprintf(stderr, "\r        \r");
      record.peakMemoryMb = peakMemoryMb();
      if (!runError.empty())
      {
         throw std::runtime_error(runError);
      }

      // Outputs. Not part of the timing.
      const fs::path folder = options.out / effect.id / safeName(model) / safeName(device + tag);
      const std::string stem = safeName(utf8(input.stem())) + (repeat > 1 ? ".r" + std::to_string(repeat) : "");
      const size_t count = static_cast<size_t>(library.numberCall("job.outputCount", Arguments().object(job)));
      std::map<std::string, size_t> namesSeen; // outputs with the same name (one for each group of text) get a number
      for (size_t index = 0; index < count; ++index)
      {
         void *output = library.call("job.output", Arguments().object(job).add(index)).value.as_object;
         NativeAudioHandle handle(library, output);
         const std::string name = library.stringCall("job.outputName", Arguments().object(job).add(index));
         const Audio result = readNativeAudio(library, output);
         record.outputSeconds = std::max(record.outputSeconds, result.seconds());
         if (options.saveOutputs)
         {
            const size_t sameName = namesSeen[name]++;
            const fs::path file = folder / (stem + "." + (name.empty() ? "output" + std::to_string(index) : safeName(name)) +
                                            (sameName ? "." + std::to_string(sameName + 1) : std::string{}) + ".wav");
            writeWav(file, result);
            record.outputs.push_back(utf8(file));
         }
      }
      const size_t ranges = static_cast<size_t>(library.numberCall("job.textRangeCount", Arguments().object(job)));
      if (ranges > 0)
      {
         std::ostringstream transcript;
         std::string all;
         for (size_t index = 0; index < ranges; ++index)
         {
            const double start = library.numberCall("job.textRangeStart", Arguments().object(job).add(index));
            const double end = library.numberCall("job.textRangeEnd", Arguments().object(job).add(index));
            const std::string text = library.stringCall("job.textRangeText", Arguments().object(job).add(index));
            char times[64];
            std::snprintf(times, sizeof(times), "%.3f\t%.3f\t", start, end);
            transcript << times << text << "\n";
            all += (all.empty() ? "" : " ") + text;
         }
         record.transcriptPreview = all.size() > 160 ? all.substr(0, 160) + "..." : all;
         if (options.saveOutputs)
         {
            const fs::path file = folder / (stem + ".transcript.tsv");
            fs::create_directories(file.parent_path());
            std::ofstream(file, std::ios::binary) << transcript.str();
            record.outputs.push_back(utf8(file));
         }
      }
      record.ok = true;
   }
   catch (const std::exception &error)
   {
      record.error = error.what();
      record.ok = false;
   }
   if (job)
   {
      try { library.destroy(job); } catch (...) {}
   }
}

// ---------------------------------------------------------------------------------------------------------------
// Model Manager: the same calls the extension's dialog makes (catalog.list, catalog.installJob, catalog.installState)

void printCatalog(Library &library, const std::string &root)
{
   const Json catalog = JsonReader(library.stringCall("catalog.list", Arguments().add(root))).read();
   std::printf("%-22s %-34s %-10s %s\n", "effect", "model", "state", "to download");
   for (const Json &model : catalog.find("models")->items)
   {
      std::printf("%-22s %-34s %-10s %.1f MB%s\n", model.str("effect").c_str(), model.str("id").c_str(), model.str("state").c_str(),
                  model.num("missingBytes") / (1024.0 * 1024.0), model.flag("downloadable", true) ? "" : "  (not downloadable)");
   }
}

// Installs (or completes, or updates) one model. Returns false on failure or cancel.
bool installModel(Library &library, const std::string &root, const std::string &token)
{
   void *job = library.call("catalog.installJob", Arguments().add(root).add(token)).value.as_object;
   std::atomic<bool> done{false};
   std::string runError;
   std::thread worker([&] {
      try { library.call("job.run", Arguments().object(job)); }
      catch (const std::exception &error) { runError = error.what(); }
      done = true;
   });
   std::string lastFile;
   while (!done)
   {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      const Json state = JsonReader(library.stringCall("catalog.installState", Arguments().object(job))).read();
      const std::string file = state.str("file");
      if (!file.empty() && file != lastFile)
      {
         lastFile = file;
         std::fprintf(stderr, "\r                                                                    \r");
         std::printf("  [%.0f/%.0f] %s\n", state.num("fileIndex"), state.num("fileCount"), file.c_str());
      }
      std::fprintf(stderr, "\r    %6.1f / %.1f MB", state.num("bytesDone") / (1024.0 * 1024.0), state.num("bytesTotal") / (1024.0 * 1024.0));
   }
   worker.join();
   std::fprintf(stderr, "\r                                        \r");
   const Json state = JsonReader(library.stringCall("catalog.installState", Arguments().object(job))).read();
   const std::string status = state.str("status");
   std::string error = state.str("error");
   if (error.empty()) error = runError;
   try { library.destroy(job); } catch (...) {}
   if (status == "installed" && runError.empty())
   {
      std::printf("  %s: installed\n", token.c_str());
      return true;
   }
   std::printf("  %s: %s%s%s\n", token.c_str(), status.empty() ? "FAILED" : status.c_str(), error.empty() ? "" : " - ", error.c_str());
   return false;
}

// ---------------------------------------------------------------------------------------------------------------
// Command line

void usage()
{
   std::puts(
      "ov_bench - run the OpenVINO AI effects from the command line\n"
      "\n"
      "  ov_bench --list                    show devices, effects, settings and installed models\n"
      "  ov_bench --catalog --models <folder>       every known model and its state under the model root\n"
      "  ov_bench --install <ids> --models <folder> download/complete/update models the way the Model Manager does\n"
      "                                              (<ids>: comma-separated model ids from --catalog; verified against\n"
      "                                              the download manifest). Exit code 1 if one fails.\n"
      "  ov_bench --effect <name> --input <file or folder> [options]\n"
      "\n"
      "Options:\n"
      "  --library <path>      the extension's native library (default: the installed dev build)\n"
      "  --models <folder>     model root (or set OPENVINO_AI_MODEL_ROOT)\n"
      "  --cache <folder>      enable the model cache in this folder (GPU/NPU compile cache); default: off\n"
      "  --effect <name>       an effect id; --list shows them\n"
      "  --input <path>        a file or a folder (.wav; .txt for text-to-speech). Repeatable; folders are\n"
      "                        searched with --recursive\n"
      "  --model <ids>         comma-separated model ids, or 'all' for every installed model (default: all)\n"
      "  --device <names>      comma-separated devices, or 'all' (default: the first device). Used for every\n"
      "                        device setting that isn't given with --set\n"
      "  --set key=value       an effect setting (see --list); repeatable\n"
      "  --vary key=a,b,c      run once for each value; repeatable (combinations are all run)\n"
      "  --repeat <n>          run each combination n times (default 1)\n"
      "  --out <folder>        where outputs and the report go (default ov_bench_results)\n"
      "  --no-save             don't write the output audio/transcripts\n"
      "  --stop-on-error       stop at the first failure (default: record it and go on)\n"
      "\n"
      "The effects, their settings and defaults come from the native library itself.\n"
      "Writes <out>/report.json and <out>/report.csv. Exit code 1 if any run failed.");
}

fs::path defaultLibrary()
{
#ifdef _WIN32
   if (const char *local = std::getenv("LOCALAPPDATA"))
   {
      const char *profile = std::getenv("AU_PROFILE");
      return fs::path(local) / "Audacity" / (profile && *profile ? profile : "Audacity4Development") / "extensions" /
             "openvino-ai-effects-dev" / "platform" / "windows" / "x86_64" / "openvino_ai_effects.dll";
   }
#endif
   return "openvino_ai_effects";
}

void collectInputs(const fs::path &path, const std::vector<std::string> &extensions, bool recursive, std::vector<fs::path> &result)
{
   auto wanted = [&](const fs::path &file) {
      const std::string extension = lowerCase(utf8(file.extension()));
      return std::find(extensions.begin(), extensions.end(), extension) != extensions.end();
   };
   if (fs::is_directory(path))
   {
      std::vector<fs::path> found;
      if (recursive)
      {
         for (const auto &entry : fs::recursive_directory_iterator(path)) if (entry.is_regular_file() && wanted(entry.path())) found.push_back(entry.path());
      }
      else
      {
         for (const auto &entry : fs::directory_iterator(path)) if (entry.is_regular_file() && wanted(entry.path())) found.push_back(entry.path());
      }
      std::sort(found.begin(), found.end());
      result.insert(result.end(), found.begin(), found.end());
   }
   else if (fs::is_regular_file(path))
   {
      result.push_back(path);
   }
   else
   {
      throw std::runtime_error("Input not found: " + utf8(path));
   }
}

std::vector<std::string> installedModels(Library &library, const std::string &effect, const std::string &root)
{
   std::vector<std::string> tokens;
   const size_t count = static_cast<size_t>(library.numberCall("models.count", Arguments().add(effect).add(root)));
   for (size_t index = 0; index < count; ++index)
   {
      tokens.push_back(library.stringCall("models.token", Arguments().add(effect).add(root).add(index)));
   }
   return tokens;
}

std::vector<std::string> deviceNames(Library &library)
{
   std::vector<std::string> names;
   const size_t count = static_cast<size_t>(library.numberCall("devices.count", Arguments()));
   for (size_t index = 0; index < count; ++index)
   {
      names.push_back(library.stringCall("devices.name", Arguments().add(index)));
   }
   return names;
}

void printList(Library &library, const std::vector<EffectInfo> &effects, const std::string &root)
{
   std::puts("Devices:");
   for (const auto &name : deviceNames(library)) std::printf("  %s\n", name.c_str());
   for (const auto &effect : effects)
   {
      std::printf("\n%s - %s (input: %s)\n", effect.id.c_str(), effect.title.c_str(), effect.textInput ? ".txt files" : ".wav files");
      std::printf("  settings (--set name=value):\n");
      for (const auto &setting : effect.settings)
      {
         if (setting.type == "model") continue; // --model
         std::string range;
         if (setting.hasRange) { char b[96]; std::snprintf(b, sizeof(b), ", %g - %g%s%s", setting.min, setting.max, setting.unit.empty() ? "" : " ", setting.unit.c_str()); range = b; }
         std::string choices;
         for (size_t c = 0; c < setting.choices.size() && c < 8; ++c) choices += (choices.empty() ? "" : ", ") + setting.choices[c].first;
         if (setting.choices.size() > 8) choices += ", ... (" + std::to_string(setting.choices.size()) + " in all)";
         std::printf("    %-14s %s%s%s  default '%s'%s%s\n", setting.id.c_str(), setting.type.c_str(), range.c_str(),
                     choices.empty() ? "" : (" {" + choices + "}").c_str(), setting.defaultText.c_str(),
                     setting.ui ? "" : "  (not shown in the dialog)", setting.repeatable ? "  (repeatable)" : "");
         if (setting.id == "device" || setting.type == "device") {}
      }
      if (root.empty())
      {
         std::printf("  models: (give --models to list them)\n");
         continue;
      }
      const auto tokens = installedModels(library, effect.id, root);
      std::printf("  installed models:%s\n", tokens.empty() ? " none" : "");
      for (const auto &token : tokens) std::printf("    %s\n", token.c_str());
      if (effect.id == "text-to-speech")
      {
         for (const auto &token : tokens)
         {
            const size_t voices = static_cast<size_t>(library.numberCall("tts.voiceCount", Arguments().add(root).add(token)));
            std::string names;
            for (size_t v = 0; v < voices; ++v) names += (v ? " " : "") + library.stringCall("tts.voiceToken", Arguments().add(root).add(token).add(v));
            std::printf("    voices of %s: %s\n", token.c_str(), names.c_str());
         }
      }
   }
}

std::string settingsText(const Settings &settings)
{
   std::string text;
   for (const auto &pair : settings) text += (text.empty() ? "" : " ") + pair.first + "=" + pair.second;
   return text;
}

double realtimeFactor(const RunRecord &r)
{
   const double audioSeconds = r.inputSeconds > 0 ? r.inputSeconds : r.outputSeconds;
   return r.ok && r.runMs > 0 ? audioSeconds / (r.runMs / 1000.0) : 0;
}

double inferMs(const RunRecord &r)
{
   return std::max(0.0, r.runMs - r.loadMs);
}

// Audio seconds per second of inference alone (without loading the models). 0 if not known.
double inferRealtimeFactor(const RunRecord &r)
{
   const double audioSeconds = r.inputSeconds > 0 ? r.inputSeconds : r.outputSeconds;
   return r.ok && r.loadsKnown && inferMs(r) > 0 ? audioSeconds / (inferMs(r) / 1000.0) : 0;
}

void writeReports(const Options &options, const std::vector<RunRecord> &records)
{
   fs::create_directories(options.out);
   std::ofstream json(options.out / "report.json", std::ios::binary | std::ios::trunc);
   json << "[\n";
   for (size_t i = 0; i < records.size(); ++i)
   {
      const RunRecord &r = records[i];
      json << " {\"effect\":" << jsonString(r.effect) << ",\"input\":" << jsonString(r.input) << ",\"model\":" << jsonString(r.model)
           << ",\"device\":" << jsonString(r.device) << ",\"repeat\":" << r.repeat << ",\"settings\":{";
      bool first = true;
      for (const auto &pair : r.settings) { json << (first ? "" : ",") << jsonString(pair.first) << ":" << jsonString(pair.second); first = false; }
      json << "},\"ok\":" << (r.ok ? "true" : "false") << ",\"error\":" << jsonString(r.error)
           << ",\"create_ms\":" << number(r.createMs) << ",\"first_progress_ms\":" << number(r.firstProgressMs)
           << ",\"run_ms\":" << number(r.runMs) << ",\"input_seconds\":" << number(r.inputSeconds)
           << ",\"output_seconds\":" << number(r.outputSeconds) << ",\"realtime_factor\":" << number(realtimeFactor(r))
           << ",\"peak_memory_mb\":" << number(r.peakMemoryMb);
      if (r.loadsKnown)
      {
         json << ",\"load_ms\":" << number(r.loadMs) << ",\"infer_ms\":" << number(inferMs(r))
              << ",\"infer_realtime_factor\":" << number(inferRealtimeFactor(r)) << ",\"loads\":[";
         for (size_t k = 0; k < r.loads.size(); ++k)
         {
            json << (k ? "," : "") << "{\"name\":" << jsonString(r.loads[k].first) << ",\"ms\":" << number(r.loads[k].second) << "}";
         }
         json << "]";
      }
      json << ",\"outputs\":[";
      for (size_t k = 0; k < r.outputs.size(); ++k) json << (k ? "," : "") << jsonString(r.outputs[k]);
      json << "]}" << (i + 1 < records.size() ? "," : "") << "\n";
   }
   json << "]\n";

   std::ofstream csv(options.out / "report.csv", std::ios::binary | std::ios::trunc);
   csv << "effect,input,model,device,repeat,settings,ok,error,create_ms,first_progress_ms,run_ms,input_seconds,output_seconds,realtime_factor,peak_memory_mb,load_ms,infer_ms,infer_realtime_factor\n";
   auto quote = [](std::string s) { std::string q = "\""; for (char c : s) { if (c == '"') q += '"'; q += c; } return q + "\""; };
   for (const RunRecord &r : records)
   {
      csv << quote(r.effect) << "," << quote(r.input) << "," << quote(r.model) << "," << quote(r.device) << "," << r.repeat << ","
          << quote(settingsText(r.settings)) << "," << (r.ok ? 1 : 0) << "," << quote(r.error) << "," << number(r.createMs) << ","
          << number(r.firstProgressMs) << "," << number(r.runMs) << "," << number(r.inputSeconds) << "," << number(r.outputSeconds) << ","
          << number(realtimeFactor(r)) << "," << number(r.peakMemoryMb) << ","
          << (r.loadsKnown ? number(r.loadMs) : std::string{}) << "," << (r.loadsKnown ? number(inferMs(r)) : std::string{}) << ","
          << (r.loadsKnown ? number(inferRealtimeFactor(r)) : std::string{}) << "\n";
   }
}
} // namespace

int main(int argc, char **argv)
{
   try
   {
      Options options;
      options.library = defaultLibrary();
      if (const char *root = std::getenv("OPENVINO_AI_MODEL_ROOT")) options.modelRoot = root;
      std::vector<std::string> inputArguments;
      for (int i = 1; i < argc; ++i)
      {
         const std::string argument = argv[i];
         auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(argument + " needs a value");
            return argv[++i];
         };
         if (argument == "--help" || argument == "-h") { usage(); return 0; }
         else if (argument == "--list") options.list = true;
         else if (argument == "--describe") options.describe = true;
         else if (argument == "--catalog") options.catalog = true;
         else if (argument == "--install") { for (auto &id : split(value(), ',')) options.install.push_back(id); }
         else if (argument == "--library") options.library = fromUtf8(value());
         else if (argument == "--models") options.modelRoot = value();
         else if (argument == "--cache") { options.cacheFolder = value(); options.cacheEnabled = true; }
         else if (argument == "--effect") options.effect = value();
         else if (argument == "--input") inputArguments.push_back(value());
         else if (argument == "--model") options.models = split(value(), ',');
         else if (argument == "--device") options.devices = split(value(), ',');
         else if (argument == "--recursive") options.recursive = true;
         else if (argument == "--repeat") options.repeat = std::max(1, std::atoi(value().c_str()));
         else if (argument == "--out") options.out = fromUtf8(value());
         else if (argument == "--no-save") options.saveOutputs = false;
         else if (argument == "--stop-on-error") options.keepGoing = false;
         else if (argument == "--set" || argument == "--vary")
         {
            const std::string text = value();
            const auto equals = text.find('=');
            if (equals == std::string::npos || equals == 0) throw std::runtime_error(argument + " expects name=value");
            const std::string key = text.substr(0, equals);
            if (argument == "--set") options.settings[key] = text.substr(equals + 1);
            else options.vary.push_back({key, split(text.substr(equals + 1), ',')});
         }
         else throw std::runtime_error("Unknown option " + argument + " (try --help)");
      }
      if (argc == 1) { usage(); return 0; }

      Library library(options.library);
      const std::vector<EffectInfo> effects = describeEffects(library, options.modelRoot);
      if (options.describe)
      {
         std::puts(library.stringCall("effects.describe", Arguments().add(options.modelRoot)).c_str());
         return 0;
      }
      if (options.list)
      {
         printList(library, effects, options.modelRoot);
         return 0;
      }
      if (options.catalog || !options.install.empty())
      {
         if (options.modelRoot.empty()) throw std::runtime_error("Give the model folder with --models (or OPENVINO_AI_MODEL_ROOT)");
         fs::create_directories(fromUtf8(options.modelRoot));
         bool allInstalled = true;
         for (const auto &token : options.install)
         {
            std::printf("Installing %s into %s\n", token.c_str(), options.modelRoot.c_str());
            try { allInstalled = installModel(library, options.modelRoot, token) && allInstalled; }
            catch (const std::exception &error) { std::printf("  %s: FAILED - %s\n", token.c_str(), error.what()); allInstalled = false; }
         }
         if (options.catalog) printCatalog(library, options.modelRoot);
         return allInstalled ? 0 : 1;
      }
      if (options.modelRoot.empty()) throw std::runtime_error("Give the model folder with --models (or OPENVINO_AI_MODEL_ROOT)");
      const auto effectIt = std::find_if(effects.begin(), effects.end(), [&](const EffectInfo &e) { return e.id == options.effect; });
      if (effectIt == effects.end()) throw std::runtime_error("Unknown or missing --effect (see --list)");
      const EffectInfo &effect = *effectIt;
      if (inputArguments.empty()) throw std::runtime_error("Give at least one --input");
      const std::vector<std::string> extensions = effect.textInput ? std::vector<std::string>{".txt"} : std::vector<std::string>{".wav"};
      for (const auto &argument : inputArguments) collectInputs(fromUtf8(argument), extensions, options.recursive, options.inputs);
      if (options.inputs.empty()) throw std::runtime_error("No input files found");

      // Only settings the effect has, and not the ones the tool itself provides.
      auto checkSetting = [&](const std::string &key) {
         const SettingInfo *info = effect.setting(key);
         if (!info) throw std::runtime_error("'" + key + "' is not a setting of " + effect.id + " (see --list)");
         if (info->type == "model") throw std::runtime_error("Use --model to choose the model");
         if (info->id == "text" || info->id == "textStart") throw std::runtime_error("The text comes from the input .txt files");
      };
      for (const auto &pair : options.settings) checkSetting(pair.first);
      for (const auto &axis : options.vary) checkSetting(axis.first);

      const std::vector<std::string> available = deviceNames(library);
      if (available.empty()) throw std::runtime_error("The library reports no inference devices");
      std::vector<std::string> devices = options.devices;
      if (devices.empty()) devices = {available.front()};
      if (devices.size() == 1 && devices[0] == "all") devices = available;
      const std::vector<std::string> installed = installedModels(library, effect.id, options.modelRoot);
      std::vector<std::string> models = options.models;
      if (models.empty() || (models.size() == 1 && models[0] == "all")) models = installed;
      if (models.empty()) throw std::runtime_error("No " + effect.id + " models are installed under " + options.modelRoot);
      for (const auto &model : models)
      {
         if (std::find(installed.begin(), installed.end(), model) == installed.end())
            throw std::runtime_error("Model '" + model + "' is not installed (installed: " + [&] { std::string s; for (auto &t : installed) s += (s.empty() ? "" : ", ") + t; return s; }() + ")");
      }

      // All combinations of the varied settings.
      std::vector<Settings> variations{Settings{}};
      for (const auto &axis : options.vary)
      {
         std::vector<Settings> next;
         for (const auto &base : variations)
            for (const auto &v : axis.second) { Settings s = base; s[axis.first] = v; next.push_back(s); }
         variations = next;
      }

      const size_t total = options.inputs.size() * models.size() * devices.size() * variations.size() * static_cast<size_t>(options.repeat);
      std::printf("%s: %zu input(s) x %zu model(s) x %zu device(s) x %zu variation(s) x %d repeat(s) = %zu run(s)\n", effect.id.c_str(),
                  options.inputs.size(), models.size(), devices.size(), variations.size(), options.repeat, total);

      std::vector<RunRecord> records;
      size_t number = 0;
      bool failed = false;
      for (const auto &model : models)
      for (const auto &device : devices)
      for (const auto &variation : variations)
      for (const auto &input : options.inputs)
      for (int repeat = 1; repeat <= options.repeat; ++repeat)
      {
         if (failed && !options.keepGoing) continue;
         ++number;
         Settings settings = options.settings;
         for (const auto &pair : variation) settings[pair.first] = pair.second;

         RunRecord record;
         record.effect = effect.id;
         record.input = utf8(input);
         record.model = model;
         record.device = device;
         record.repeat = repeat;
         record.settings = settings;
         std::string tag;
         for (const auto &pair : variation) tag += "_" + pair.first + "=" + pair.second;

         std::printf("[%zu/%zu] %s | %s | %s%s%s%s\n", number, total, utf8(input.filename()).c_str(), model.c_str(), device.c_str(),
                     tag.empty() ? "" : " |", tag.c_str(), options.repeat > 1 ? (" | run " + std::to_string(repeat)).c_str() : "");
         runOne(library, options, effect, input, model, device, settings, options.repeat > 1 ? repeat : 1, record, tag);
         if (record.ok)
         {
            std::printf("    ok: run %.2f s (create %.0f ms, first progress %.0f ms), %.2fx realtime, peak memory %.0f MB\n", record.runMs / 1000.0,
                        record.createMs, record.firstProgressMs, realtimeFactor(record), record.peakMemoryMb);
            if (record.loadsKnown)
            {
               std::printf("    of which loading the models %.2f s, running them %.2f s (%.2fx realtime)\n", record.loadMs / 1000.0,
                           inferMs(record) / 1000.0, inferRealtimeFactor(record));
               for (const auto &load : record.loads) std::printf("      %-48s %8.2f s\n", load.first.c_str(), load.second / 1000.0);
            }
            if (!record.transcriptPreview.empty()) std::printf("    \"%s\"\n", record.transcriptPreview.c_str());
         }
         else
         {
            failed = true;
            std::printf("    FAILED: %s\n", record.error.c_str());
         }
         records.push_back(std::move(record));
         writeReports(options, records); // after every run, so a crash or Ctrl+C loses nothing
      }
      std::printf("\nReport: %s\n", utf8(options.out / "report.json").c_str());
      return failed ? 1 : 0;
   }
   catch (const std::exception &error)
   {
      std::fprintf(stderr, "ov_bench: %s\n", error.what());
      return 2;
   }
}
