// Copyright (C) 2023 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "OVSpeechToTextGenAI.h"
#include "OpenVINOPluginPrefs.h"
#include "LoadEffects.h"
#include "WaveTrack.h"
#include "EffectOutputTracks.h"
#include "effects/EffectEditor.h"
#include <future>
#include <chrono>


#include <math.h>

#include <wx/intl.h>
#include <wx/choice.h>
#include <wx/intl.h>
#include <wx/valgen.h>
#include <wx/checkbox.h>
#include <wx/log.h>
#include <wx/textctrl.h>
#include <wx/sizer.h>

#include "AnalysisTracks.h"
#include "ShuttleGui.h"
#include "widgets/valnum.h"

#include "BasicUI.h"

#include "LabelTrack.h"
#include "WaveTrack.h"

#include "Mix.h"
#include "MixAndRender.h"
#include "Project.h"
#include "FileNames.h"
#include "CodeConversions.h"

#include "OVStringUtils.h"

#include <openvino/openvino.hpp>
#include "openvino/genai/automatic_speech_recognition/pipeline.hpp"
#ifdef OPENVINO_GENAI_ENABLE_VAD
// Experimental OpenVINO GenAI API, not in every GenAI build. See OPENVINO_GENAI_ENABLE_VAD in CMakeLists.txt.
#include "openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp"
#endif

#include "OVModelManagerUI.h"

struct ovgenai_whisper_lang_entry
{
   std::string lang_full_string;
   std::string lang_code_string;
};

static const std::vector< ovgenai_whisper_lang_entry > g_lang_entries = {
    { "english", "<|en|>" },
    { "afrikaans", "<|af|>" },
    { "albanian", "<|sq|>" },
    { "amharic", "<|am|>" },
    { "arabic", "<|ar|>" },
    { "armenian", "<|hy|>" },
    { "assamese", "<|as|>" },
    { "azerbaijani", "<|az|>" },
    { "bashkir", "<|ba|>" },
    { "basque", "<|eu|>" },
    { "belarusian", "<|be|>" },
    { "bengali", "<|bn|>" },
    { "bosnian", "<|bs|>" },
    { "breton", "<|br|>" },
    { "bulgarian", "<|bg|>" },
    { "catalan", "<|ca|>" },
    { "chinese", "<|zh|>" },
    { "croatian", "<|hr|>" },
    { "czech", "<|cs|>" },
    { "danish", "<|da|>" },
    { "dutch", "<|nl|>" },
    { "estonian", "<|et|>" },
    { "faroese", "<|fo|>" },
    { "finnish", "<|fi|>" },
    { "french", "<|fr|>" },
    { "galician", "<|gl|>" },
    { "georgian", "<|ka|>" },
    { "german", "<|de|>" },
    { "greek", "<|el|>" },
    { "gujarati", "<|gu|>" },
    { "haitian creole", "<|ht|>" },
    { "hausa", "<|ha|>" },
    { "hawaiian", "<|haw|>" },
    { "hebrew", "<|he|>" },
    { "hindi", "<|hi|>" },
    { "hungarian", "<|hu|>" },
    { "icelandic", "<|is|>" },
    { "indonesian", "<|id|>" },
    { "italian", "<|it|>" },
    { "japanese", "<|ja|>" },
    { "javanese", "<|jw|>" },
    { "kannada", "<|kn|>" },
    { "kazakh", "<|kk|>" },
    { "khmer", "<|km|>" },
    { "korean", "<|ko|>" },
    { "lao", "<|lo|>" },
    { "latin", "<|la|>" },
    { "latvian", "<|lv|>" },
    { "lingala", "<|ln|>" },
    { "lithuanian", "<|lt|>" },
    { "luxembourgish", "<|lb|>" },
    { "macedonian", "<|mk|>" },
    { "malagasy", "<|mg|>" },
    { "malay", "<|ms|>" },
    { "malayalam", "<|ml|>" },
    { "maltese", "<|mt|>" },
    { "maori", "<|mi|>" },
    { "marathi", "<|mr|>" },
    { "mongolian", "<|mn|>" },
    { "myanmar", "<|my|>" },
    { "nepali", "<|ne|>" },
    { "norwegian", "<|no|>" },
    { "nynorsk", "<|nn|>" },
    { "occitan", "<|oc|>" },
    { "pashto", "<|ps|>" },
    { "persian", "<|fa|>" },
    { "polish", "<|pl|>" },
    { "portuguese", "<|pt|>" },
    { "punjabi", "<|pa|>" },
    { "romanian", "<|ro|>" },
    { "russian", "<|ru|>" },
    { "sanskrit", "<|sa|>" },
    { "serbian", "<|sr|>" },
    { "shona", "<|sn|>" },
    { "sindhi", "<|sd|>" },
    { "sinhala", "<|si|>" },
    { "slovak", "<|sk|>" },
    { "slovenian", "<|sl|>" },
    { "somali", "<|so|>" },
    { "spanish", "<|es|>" },
    { "sundanese", "<|su|>" },
    { "swahili", "<|sw|>" },
    { "swedish", "<|sv|>" },
    { "tagalog", "<|tl|>" },
    { "tajik", "<|tg|>" },
    { "tamil", "<|ta|>" },
    { "tatar", "<|tt|>" },
    { "telugu", "<|te|>" },
    { "thai", "<|th|>" },
    { "tibetan", "<|bo|>" },
    { "turkish", "<|tr|>" },
    { "turkmen", "<|tk|>" },
    { "ukrainian", "<|uk|>" },
    { "urdu", "<|ur|>" },
    { "uzbek", "<|uz|>" },
    { "vietnamese", "<|vi|>" },
    { "welsh", "<|cy|>" },
    { "yiddish", "<|yi|>" },
    { "yoruba", "<|yo|>" },
};

const ComponentInterfaceSymbol EffectOVSpeechToTextGenAI::Symbol
{ wxT("Whisper Transcription"), XO("Speech-to-Text") };

namespace { BuiltinEffectsModule::Registration< EffectOVSpeechToTextGenAI > reg; }

// hack to get around 'AddAnalysisTrack' and 'ModifyAnalysisTrack' not tagged with AUDACITY_DLL_API
static std::shared_ptr<AddedAnalysisTrack> MyAddAnalysisTrack(
   Effect& effect, const wxString& name)
{
   return std::shared_ptr<AddedAnalysisTrack>
   { safenew AddedAnalysisTrack{ &effect, name } };
}

BEGIN_EVENT_TABLE(EffectOVSpeechToTextGenAI, wxEvtHandler)
    EVT_CHECKBOX(ID_Type_AdvancedCheckbox, EffectOVSpeechToTextGenAI::OnAdvancedCheckboxChanged)
    EVT_BUTTON(ID_Type_DeviceInfoButton, EffectOVSpeechToTextGenAI::OnDeviceInfoButtonClicked)
    EVT_BUTTON(ID_Type_ModelManagerButton, EffectOVSpeechToTextGenAI::OnModelManagerButtonClicked)
END_EVENT_TABLE()

EffectOVSpeechToTextGenAI::EffectOVSpeechToTextGenAI()
{
   ov::Core core;
   auto devices = core.get_available_devices();

   for (auto d : devices)
   {
      //GNA devices are not supported
      if (d.find("GNA") != std::string::npos) continue;

      m_simple_to_full_device_map.push_back({ d, core.get_property(d, "FULL_DEVICE_NAME").as<std::string>() });

      mSupportedDevices.push_back(d);
   }

   for (auto d : mSupportedDevices)
   {
      mGuiDeviceSelections.push_back({ TranslatableString{ wxString(d), {}} });
   }

   mSupportedModes = { "transcribe", "translate" };

   for (auto m : mSupportedModes)
   {
      mGuiModeSelections.push_back({ TranslatableString{ wxString(m), {}} });
   }

   mSupportedLanguages.push_back("auto");
   for (auto &e : g_lang_entries)
   {
      mSupportedLanguages.push_back(e.lang_full_string);
   }

   for (auto &l : mSupportedLanguages)
   {
      mGuiLanguageSelections.push_back({ TranslatableString{ wxString(l), {}} });
   }
}

EffectOVSpeechToTextGenAI::~EffectOVSpeechToTextGenAI()
{
}

ComponentInterfaceSymbol EffectOVSpeechToTextGenAI::GetSymbol() const
{
   return Symbol;
}

TranslatableString EffectOVSpeechToTextGenAI::GetDescription() const
{
   return XO("Creates a label track with transcribed text from spoken audio");
}

VendorSymbol EffectOVSpeechToTextGenAI::GetVendor() const
{
   return XO("OpenVINO AI Effects");
}

EffectType EffectOVSpeechToTextGenAI::GetType() const
{
   return EffectTypeAnalyze;
}

bool EffectOVSpeechToTextGenAI::Process(EffectInstance&, EffectSettings&)
{
   try
   {
      mIsCancelled = false;

      if (mSupportedModels.empty())
      {
         EffectUIServices::DoMessageBox(*this,
            XO("Speech-to-Text failed. There don't seem to be any speech recognition models installed."),
            wxICON_STOP,
            XO("Error"));
         return false;
      }


      //  two label tracks, making the transition at each speaker turn.
      auto model_variant = mSupportedModels[m_modelSelectionChoice];

      // Do not use mWaveTracks here.  We will possibly DELETE tracks,
      // so we must use the "real" tracklist.
      EffectOutputTracks outputs{ *mTracks, GetType(), {{ mT0, mT1 }} };
      bool bGoodResult = true;

      // Determine the total time (in samples) used by all of the target tracks
      sampleCount totalTime = 0;

      //maybe this needs to be in the trackRange loop? The behavior right now is that it will
      // iterate through all selected tracks and dump all of the results in the same label
      // track... which isn't great.
      std::shared_ptr<AddedAnalysisTrack> addedTrack0;
      std::shared_ptr<AddedAnalysisTrack> addedTrack1;

      LabelTrack* lt0{};
      std::string label_track_name = "Transcription";

      label_track_name = label_track_name + "(" + model_variant + ")";
      addedTrack0 = (MyAddAnalysisTrack(*this, label_track_name)), lt0 = addedTrack0->get();

      //resample all tracks to 16khz
      for (auto pOutWaveTrack : outputs.Get().Selected<WaveTrack>())
      {
         auto rate = pOutWaveTrack->GetRate();
         if (rate != 16000)
         {
            mProgress->SetMessage(XO("Resampling to 16khz"));
            pOutWaveTrack->Resample(16000, mProgress);
         }
      }

      sampleCount curTime = 0;

      // Convert stereo tracks to mono
      for (auto pOutWaveTrack : outputs.Get().Selected<WaveTrack>())
      {
         if (pOutWaveTrack->Channels().size() > 1)
         {
            auto start = pOutWaveTrack->TimeToLongSamples(pOutWaveTrack->GetStartTime());
            auto end = pOutWaveTrack->TimeToLongSamples(pOutWaveTrack->GetEndTime());

            totalTime += (end - start);

            bGoodResult = ProcessStereoToMono(curTime, totalTime, *pOutWaveTrack);
            if (!bGoodResult)
            {
               return false;
            }
         }
      }

      mProgress->SetMessage(XO("Running Speech-to-Text using OpenVINO"));

      //finally, run whisper
      for (auto pOutWaveTrack : outputs.Get().Selected<WaveTrack>())
      {
         bGoodResult = ProcessSpeechToText(pOutWaveTrack, lt0);

         if (!bGoodResult || mIsCancelled)
            break;
      }

      //we intentionally do not commit. We made changes (sample rate, stereo-to-mono) to the input tracks that
      // we want to throw away.
      //outputs.Commit();

      if (bGoodResult && !mIsCancelled)
      {
         // No cancellation, so commit the addition of the track.
         addedTrack0->Commit();
         if (addedTrack1)
            addedTrack1->Commit();
      }

      return bGoodResult;
   }
   catch (const std::exception& error) {
      wxLogError("In Speech-to-Text Effect, exception: %s", error.what());
      EffectUIServices::DoMessageBox(*this,
         XO("Speech-to-Text failed. See details in Help->Diagnostics->Show Log..."),
         wxICON_STOP,
         XO("Error"));
   }

   return false;
}

bool EffectOVSpeechToTextGenAI::ProcessStereoToMono(sampleCount& curTime, sampleCount totalTime, WaveTrack& track)
{
   auto idealBlockLen = track.GetMaxBlockSize() * 2;
   bool bResult = true;
   sampleCount processed = 0;

   const auto start = track.GetStartTime();
   const auto end = track.GetEndTime();

   Mixer::Inputs tracks;
   tracks.emplace_back(
      track.SharedPointer<const SampleTrack>(), GetEffectStages(track));

   Mixer mixer(
      move(tracks), std::nullopt,
      true, // Throw to abort mix-and-render if read fails:
      Mixer::WarpOptions{ inputTracks()->GetOwner() }, start, end, 1,
      idealBlockLen,
      false, // Not interleaved
      track.GetRate(), floatSample);

   // Always make mono output; don't use EmptyCopy
   auto outTrack = track.EmptyCopy(1);
   auto tempList = TrackList::Temporary(nullptr, outTrack);
   outTrack->ConvertToSampleFormat(floatSample);

   double denominator = track.GetChannelVolume(0) + track.GetChannelVolume(1);
   while (auto blockLen = mixer.Process()) {
      auto buffer = mixer.GetBuffer();
      for (auto i = 0; i < blockLen; i++)
         ((float*)buffer)[i] /= denominator;

      // If mixing channels that both had only 16 bit effective format
      // (for example), and no gains or envelopes, still there should be
      // dithering because of the averaging above, which may introduce samples
      // lying between the quantization levels.  So use widestSampleFormat.
      outTrack->Append(0,
         buffer, floatSample, blockLen, 1, widestSampleFormat);

      curTime += blockLen;
      if (TotalProgress(curTime.as_double() / totalTime.as_double()))
         return false;
   }
   outTrack->Flush();

   track.Clear(start, end);
   track.Paste(start, *outTrack);

   return bResult;
}

bool EffectOVSpeechToTextGenAI::ProcessSpeechToText(WaveTrack* mono, LabelTrack* lt0)
{
   double trackStart = mono->GetStartTime();
   double trackEnd = mono->GetEndTime();

   // Set the current bounds to whichever left marker is
   // greater and whichever right marker is less:
   const double curT0 = std::max(trackStart, mT0);
   const double curT1 = std::min(trackEnd, mT1);

   std::cout << "curT0 = " << curT0 << std::endl;
   std::cout << "curT1 = " << curT1 << std::endl;
   double label_time_offset = mT0 < curT0 ? curT0 : mT0;

   bool ret = true;
   if (curT1 > curT0) {
      auto start = mono->TimeToLongSamples(curT0);
      auto end = mono->TimeToLongSamples(curT1);

      //Get the length of the buffer (as double). len is
      //used simple to calculate a progress meter, so it is easier
      //to make it a double now than it is to do it later
      auto len = (end - start).as_double();

      size_t total_samples = (end - start).as_size_t();
      std::vector<float> mono_samples;
      mono_samples.resize(total_samples);

      float* buf[1] = { mono_samples.data() };
      bool bOkay = mono->GetFloats(0, 1, buf, start, total_samples);
      if (!bOkay)
      {
         throw std::runtime_error("unable to get all mono samples. GetFloats() failed for " +
            std::to_string(total_samples) + " samples");
      }

      ret = Transcribe(mono_samples, lt0, label_time_offset);
   }
   else
   {
      throw std::runtime_error("unexpected case encountered where curT0 (" + std::to_string(curT0) +
         ") <= curT1(" + std::to_string(curT1) + ")");
   }

   return ret;
}

bool EffectOVSpeechToTextGenAI::UpdateProgress(double perc)
{
   std::lock_guard<std::mutex> guard(mMutex);
   mProgressFrac = perc;

   return mIsCancelled;
}

namespace {

// A label produced by a transcription run. Times are in seconds, relative to the
// start of the audio that was handed to Transcribe().
struct AsrLabelEntry
{
   double start_ts;
   double end_ts;
   std::string text;
};

// Shared state between the worker thread (that runs Whisper) and the UI polling loop.
struct AsrRunContext
{
   std::mutex& mutex;
   bool& is_cancelled;
   float& progress_frac;
   std::string& progress_message;

   bool IsCancelled() const
   {
      std::lock_guard<std::mutex> guard(mutex);
      return is_cancelled;
   }

   // Sets the progress fraction and returns true if the user cancelled.
   bool UpdateProgress(double perc) const
   {
      std::lock_guard<std::mutex> guard(mutex);
      progress_frac = static_cast<float>(perc);
      return is_cancelled;
   }

   void SetMessage(const std::string& message) const
   {
      std::lock_guard<std::mutex> guard(mutex);
      progress_message = message;
   }
};

// Used when VAD is *not* enabled. ASRPipeline processes the audio in 30-second chunks, and
// this streamer gets called back once per chunk, which is used to estimate progress.
class ProgressEstimatingStreamer : public ov::genai::StreamerBase
{
public:
   ProgressEstimatingStreamer(const AsrRunContext& ctx, size_t total_samples)
   : _ctx(ctx) {

      //first calculate the total time in seconds
      size_t total_time = total_samples / 16000;
      if ((total_time % 30) != 0)
      {
         total_time = ((total_time / 30) + 1) * 30;
      }

      _total_expected_callbacks = (total_time / 30) + 1;

   }
   ov::genai::StreamingStatus write(int64_t token) override {
      return ov::genai::StreamingStatus::RUNNING;
   }

   ov::genai::StreamingStatus write(const std::vector<int64_t>& tokens) override {
      _n_write_calls++;
      double perc_complete = static_cast<double>(_n_write_calls) / static_cast<double>(_total_expected_callbacks);

      if (perc_complete > 1) {
         perc_complete = 1;
      }

      auto bCancelled = _ctx.UpdateProgress(perc_complete);
      if (bCancelled) {
         return ov::genai::StreamingStatus::CANCEL;
      }
      return ov::genai::StreamingStatus::RUNNING;
   }

   void end() override {
   }

private:
   AsrRunContext _ctx;
   int _total_expected_callbacks;
   int _n_write_calls = 0;
};

// Used when VAD is enabled. Progress is tracked per VAD segment, so this streamer
// only exists to allow cancelling an in-flight ASRPipeline::generate() call.
class CancelOnlyStreamer : public ov::genai::StreamerBase
{
public:
   explicit CancelOnlyStreamer(const AsrRunContext& ctx)
   : _ctx(ctx) {}

   ov::genai::StreamingStatus write(int64_t token) override {
      return ov::genai::StreamingStatus::RUNNING;
   }

   ov::genai::StreamingStatus write(const std::vector<int64_t>& tokens) override {
      return _ctx.IsCancelled() ? ov::genai::StreamingStatus::CANCEL : ov::genai::StreamingStatus::RUNNING;
   }

   void end() override {}

private:
   AsrRunContext _ctx;
};

// Returns the path of the first installed VAD model (as reported by the model manager),
// or an empty string if none are installed.
std::string FindInstalledVadModelPath()
{
#ifdef OPENVINO_GENAI_ENABLE_VAD
   auto collection = OVModelManager::instance().GetModelCollection(OVModelManager::VadName());
   for (const auto& model_info : collection->models) {
      if (model_info && model_info->installed) {
         return model_info->installation_path;
      }
   }
#endif
   // Without VAD support in the build, this acts as if no VAD model is installed (the UI greys out the VAD check box).
   return {};
}

struct VadParams
{
   int max_end_silence_ms;
   int max_segment_ms;
   float speech_noise_threshold;
};

// Transcribe the entire audio in one ASRPipeline::generate() call. Labels come from the
// timestamps that Whisper itself generates. (config.return_timestamps must be true)
std::vector<AsrLabelEntry> RunAsrWholeSelection(
   const AsrRunContext& ctx,
   ov::genai::ASRPipeline& pipeline,
   const ov::genai::ASRGenerationConfig& config,
   const std::vector<float>& mono_samples)
{
   OVLocaleWorkaround wa;

   ctx.SetMessage("Running Speech-to-Text using OpenVINO");
   auto streamer = std::make_shared< ProgressEstimatingStreamer >(ctx, mono_samples.size());
   auto result = pipeline.generate(mono_samples, config, streamer);

   std::vector<AsrLabelEntry> entries;
   if (result.chunks && !result.chunks->empty()) {
      for (const auto& chunk : result.chunks->front()) {
         entries.push_back({ chunk.start_ts, chunk.end_ts, chunk.text });
      }
   }
   return entries;
}

#ifdef OPENVINO_GENAI_ENABLE_VAD
// Run VAD over the audio, then transcribe each detected speech segment separately. Labels come
// exclusively from the VAD timestamps. (config.return_timestamps should be false)
std::vector<AsrLabelEntry> RunAsrWithVad(
   const AsrRunContext& ctx,
   ov::genai::ASRPipeline& pipeline,
   const ov::genai::ASRGenerationConfig& config,
   const std::vector<float>& mono_samples,
   const std::string& vad_model_path,
   const VadParams& vad_params)
{
   OVLocaleWorkaround wa;

   ctx.SetMessage("Detecting speech (VAD)");

   // 1. Run VAD over the whole selection. Timestamps are in seconds relative to mono_samples[0].
   std::vector<ov::genai::SpeechTimestamp> vad_segments;
   {
      ov::genai::VAD vad(vad_model_path, "CPU");
      auto vad_results = vad.get_speech_timestamps(
         mono_samples,
         ov::genai::max_end_silence_time_ms(static_cast<size_t>(vad_params.max_end_silence_ms)),
         ov::genai::max_single_segment_time_ms(static_cast<size_t>(vad_params.max_segment_ms)),
         ov::genai::speech_noise_threshold(static_cast<double>(vad_params.speech_noise_threshold)));
      if (!vad_results.empty())
         vad_segments = std::move(vad_results.front());
   }

   std::cout << "VAD found " << vad_segments.size() << " speech segment(s)" << std::endl;

   // 2. Transcribe each VAD segment separately.
   auto streamer = std::make_shared< CancelOnlyStreamer >(ctx);
   std::vector<AsrLabelEntry> entries;
   const size_t total_segments = vad_segments.size();
   for (size_t i = 0; i < total_segments; i++)
   {
      if (ctx.IsCancelled())
         break;

      ctx.SetMessage("Running Speech-to-Text using OpenVINO (segment " +
         std::to_string(i + 1) + " of " + std::to_string(total_segments) + ")");

      const auto& seg = vad_segments[i];
      size_t s0 = static_cast<size_t>(std::max(0.0, seg.start_ts) * 16000.0);
      size_t s1 = static_cast<size_t>(std::max(0.0, seg.end_ts) * 16000.0);
      s0 = std::min(s0, mono_samples.size());
      s1 = std::min(s1, mono_samples.size());
      if (s1 <= s0)
         continue;

      std::vector<float> segment_audio(mono_samples.begin() + s0, mono_samples.begin() + s1);

      auto result = pipeline.generate(segment_audio, config, streamer);

      std::string text = result.texts.empty() ? std::string{} : result.texts.front();
      entries.push_back({ seg.start_ts, seg.end_ts, std::move(text) });

      ctx.UpdateProgress(static_cast<double>(i + 1) / static_cast<double>(total_segments));
   }

   return entries;
}
#endif // OPENVINO_GENAI_ENABLE_VAD

} // anonymous namespace

bool EffectOVSpeechToTextGenAI::Transcribe(std::vector<float>& mono_samples, LabelTrack* lt0, double start_time)
{
   bool ret = true;

   std::string device_name = mSupportedDevices[m_deviceSelectionChoice];
   std::cout << "Creating ov::genai::ASRPipeline with device = " << device_name << std::endl;

   std::string ui_model_name = mSupportedModels[m_modelSelectionChoice];
   auto model_collection = OVModelManager::instance().GetModelCollection(OVModelManager::SpeechToTextName());

   std::shared_ptr< OVModelManager::ModelInfo > retrieved_model_info;
   for (auto model_info : model_collection->models) {
      if (model_info && model_info->installed && model_info->model_name == ui_model_name)
      {
         retrieved_model_info = model_info;
      }
   }

   if (!retrieved_model_info) {
      throw std::runtime_error("Couldn't retrieve installed model info for " + ui_model_name);
   }

   auto model_path = retrieved_model_info->installation_path;
   std::cout << "model_path = " << model_path << std::endl;

   std::shared_ptr< ov::genai::ASRPipeline > pipeline;

   ov::AnyMap properties;
   if (OpenVINOPluginSettings::ReadEnableCache() && device_name != "CPU") {
      auto cache_folder = FileNames::MkDir(wxFileName(OpenVINOPluginSettings::GetOrCreateCompiledModelCacheDir()).GetFullPath());
      auto cache_path = wstring_to_string(wxFileName(cache_folder).GetFullPath().ToStdWstring());
      std::cout << "Setting cache_dir to " << cache_path << std::endl;
      properties = { ov::cache_dir(cache_path) };
   }

   {
      std::future_status status;
      float total_time = 0.f;

      auto init_pipeline_fut = std::async(std::launch::async, [&model_path, &device_name, &properties]() {
         OVLocaleWorkaround wa;
         return std::make_shared< ov::genai::ASRPipeline >(model_path, device_name, properties);
         });

      do {
         using namespace std::chrono_literals;
         status = init_pipeline_fut.wait_for(0.5s);
         {
            std::string message = "Loading AI Model for " + device_name + "...";
            if (total_time > 10)
            {
               message += " (This could take a while if this is the first time running this feature with this device)";
            }
            TotalProgress(0.01, TranslatableString{ wxString(message), {} });
         }

         total_time += 0.5;

      } while (status != std::future_status::ready);

      pipeline = init_pipeline_fut.get();
   }

   if (!pipeline)
   {
      throw std::runtime_error("Speech recognition pipeline creation / initialization failed");
   }

   ov::genai::ASRGenerationConfig config = pipeline->get_generation_config();
   config.max_new_tokens = SIZE_MAX;

   if (config.is_multilingual)
   {
      std::string slang = mSupportedLanguages[m_languageSelectionChoice];
      if (slang == "auto")
      {
         config.language = std::optional<std::string>{};

         std::cout << "config.language = {} (auto)" << std::endl;
      }
      else
      {
         bool bFound = false;
         for (auto& e : g_lang_entries)
         {
            if (slang == e.lang_full_string)
            {
               bFound = true;
               config.language = e.lang_code_string;
               break;
            }
         }

         if (!bFound)
         {
            throw std::runtime_error("Invalid language selection!");
         }

         std::cout << "config.language = " << *config.language << std::endl;
      }

      std::string smode = mSupportedModes[m_modeSelectionChoice];
      config.task = smode;
      std::cout << "config.task = " << *config.task << std::endl;
   }

   // Note: initial prompt is not supported for NPU yet.
   if (!mInitialPrompt.empty() && device_name != "NPU")
   {
      std::cout << "Setting config.initial_prompt: " << mInitialPrompt << std::endl;
      config.initial_prompt = mInitialPrompt;
   }

   // Note: hotwords is not supported for NPU yet.
   if (!mHotwords.empty() && device_name != "NPU")
   {
      std::cout << "Setting config.hotwords: " << mHotwords << std::endl;
      config.hotwords = mHotwords;
   }

   AsrRunContext ctx{ mMutex, mIsCancelled, mProgressFrac, mProgMessage };
   mProgressFrac = 0.0;
   mProgMessage = "Running Speech-to-Text using OpenVINO";

   std::function< std::vector<AsrLabelEntry>() > run_task;
#ifdef OPENVINO_GENAI_ENABLE_VAD
   if (mUseVad)
   {
      auto vad_model_path = FindInstalledVadModelPath();
      if (vad_model_path.empty())
      {
         throw std::runtime_error("Voice Activity Detection is enabled, but no VAD model is installed. "
            "Disable it, or install a VAD model using the Model Manager.");
      }
      std::cout << "vad_model_path = " << vad_model_path << std::endl;

      // Label times come exclusively from VAD, so Whisper timestamps are not needed.
      config.return_timestamps = false;

      const VadParams vad_params{ mVadMaxEndSilenceMs, mVadMaxSegmentMs, mVadSpeechNoiseThreshold };
      run_task = [&ctx, &pipeline, &config, &mono_samples, vad_model_path, vad_params]() {
         return RunAsrWithVad(ctx, *pipeline, config, mono_samples, vad_model_path, vad_params);
      };
   }
   else
#else
   if (mUseVad)
   {
      throw std::runtime_error("Voice Activity Detection is not supported by this build.");
   }
#endif
   {
      config.return_timestamps = true;

      run_task = [&ctx, &pipeline, &config, &mono_samples]() {
         return RunAsrWholeSelection(ctx, *pipeline, config, mono_samples);
      };
   }

   auto asr_parallel_run_future = std::async(std::launch::async, run_task);

   std::future_status status;
   do {
      using namespace std::chrono_literals;
      status = asr_parallel_run_future.wait_for(0.5s);
      {
         std::lock_guard<std::mutex> guard(mMutex);
         mProgress->SetMessage(TranslatableString{ wxString(mProgMessage), {} });
         if (TotalProgress(mProgressFrac))
         {
            mIsCancelled = true;
         }
      }

   } while (status != std::future_status::ready);

   auto label_entries = asr_parallel_run_future.get();

   // Note: if nothing was transcribed (e.g. silence / no speech detected), there are no labels to add.
   for (auto& entry : label_entries) {
      auto wxText = wxString::FromUTF8(entry.text);
      if (mUseVad)
      {
         wxText = wxText.Trim(true).Trim(false);
         if (wxText.empty())
            continue;
      }

      lt0->AddLabel(SelectedRegion(entry.start_ts + start_time, entry.end_ts + start_time), wxText);
   }

   return ret;
}

void EffectOVSpeechToTextGenAI::show_or_hide_advanced_options()
{
   if (advancedSizer)
   {
      advancedSizer->ShowItems(mbAdvanced);
      advancedSizer->Layout();
   }
}

void EffectOVSpeechToTextGenAI::OnAdvancedCheckboxChanged(wxCommandEvent& evt)
{
   mbAdvanced = mShowAdvancedOptionsCheckbox->GetValue();

   show_or_hide_advanced_options();

   if (mUIParent)
   {
      mUIParent->Layout();
      mUIParent->SetMinSize(mUIParent->GetSizer()->GetMinSize());
      mUIParent->SetSize(mUIParent->GetSizer()->GetMinSize());
      mUIParent->Fit();

      auto p = mUIParent->GetParent();
      if (p)
      {
         p->Fit();
      }

   }
}

void EffectOVSpeechToTextGenAI::OnDeviceInfoButtonClicked(wxCommandEvent& evt)
{
   std::string device_mapping_str = "";
   for (auto e : m_simple_to_full_device_map)
   {
      device_mapping_str += e.first + " = " + e.second;
      device_mapping_str += "\n";
   }
   auto v = TranslatableString(device_mapping_str, {});

   EffectUIServices::DoMessageBox(*this,
      v,
      wxICON_INFORMATION,
      XO("OpenVINO Device Details"));
}

bool EffectOVSpeechToTextGenAI::TransferDataToWindow(const EffectSettings&)
{
   if (!mUIParent || !mUIParent->TransferDataToWindow())
   {
      return false;
   }

   if (mGuiModelSelections.empty())
   {
      wxLogInfo("OpenVINO Speech-to-Text has no models installed.");
      EffectEditor::EnableApply(mUIParent, false);
   }

   return true;
}

bool EffectOVSpeechToTextGenAI::TransferDataFromWindow(EffectSettings&)
{
   if (!mUIParent || !mUIParent->Validate() || !mUIParent->TransferDataFromWindow())
   {
      return false;
   }

   mInitialPrompt = audacity::ToUTF8(mInitialPromptCtrl->GetLineText(0));
   mHotwords = audacity::ToUTF8(mHotwordsCtrl->GetLineText(0));
   mUseVad = mUseVadCheckbox && mUseVadCheckbox->IsEnabled() && mUseVadCheckbox->GetValue();

   return true;
}

void EffectOVSpeechToTextGenAI::UpdateVadControlsEnabled()
{
   const bool enable = mUseVadCheckbox && mUseVadCheckbox->IsEnabled() && mUseVadCheckbox->GetValue();
   if (mVadMaxEndSilenceCtrl) mVadMaxEndSilenceCtrl->Enable(enable);
   if (mVadMaxSegmentCtrl) mVadMaxSegmentCtrl->Enable(enable);
   if (mVadThresholdCtrl) mVadThresholdCtrl->Enable(enable);
}

void EffectOVSpeechToTextGenAI::OnModelManagerButtonClicked(wxCommandEvent& evt)
{
   ShowModelManagerDialog();
}

std::unique_ptr<EffectEditor> EffectOVSpeechToTextGenAI::PopulateOrExchange(
   ShuttleGui& S, EffectInstance&, EffectSettingsAccess& access,
   const EffectOutputs*)
{
   mUIParent = S.GetParent();

   auto collection = OVModelManager::instance().GetModelCollection(OVModelManager::SpeechToTextName());
   for (auto& model_info : collection->models) {
      if (model_info->installed) {
         if (std::find(mSupportedModels.begin(), mSupportedModels.end(), model_info->model_name) == mSupportedModels.end()) {
            mSupportedModels.push_back(model_info->model_name);
         }
      }
   }

   mGuiModelSelections.clear();
   for (auto& m : mSupportedModels)
   {
      mGuiModelSelections.push_back({ TranslatableString{ wxString(m), {}} });
   }

   OVModelManager::InstalledCallback callback =
      [this](const std::string& model_name) {
      wxTheApp->CallAfter([=]() {
         if (std::find(mSupportedModels.begin(), mSupportedModels.end(), model_name) == mSupportedModels.end()) {
            mSupportedModels.push_back(model_name);
            mGuiModelSelections.push_back({ TranslatableString{ wxString(model_name), {}} });
         }

         if (mUIParent)
         {
            EffectEditor::EnableApply(mUIParent, true);
            if (mTypeChoiceModelCtrl)
            {
               mTypeChoiceModelCtrl->Append(wxString(model_name));

               if (mTypeChoiceModelCtrl->GetCount() == 1) {
                  mTypeChoiceModelCtrl->SetSelection(mTypeChoiceModelCtrl->GetCount() - 1);
               }
            }
         }
         });
      };

   OVModelManager::instance().register_installed_callback(OVModelManager::SpeechToTextName(), callback);

   S.AddSpace(0, 5);
   S.StartVerticalLay();
   {
      S.StartStatic(XO(""), wxLEFT);
      {
         S.StartMultiColumn(4, wxEXPAND);
         {
            mTypeChoiceDeviceCtrl = S.Id(ID_Type)
               .MinSize({ -1, -1 })
               .Validator<wxGenericValidator>(&m_deviceSelectionChoice)
               .AddChoice(XXO("OpenVINO Inference Device:"),
                  Msgids(mGuiDeviceSelections.data(), mGuiDeviceSelections.size()));
            S.AddVariableText(XO(""));

            auto device_info_button = S.Id(ID_Type_DeviceInfoButton).AddButton(XO("Device Details..."));

            S.SetStretchyCol(2);
         }
         S.EndMultiColumn();
      }
      S.EndStatic();

      S.StartMultiColumn(1, wxLEFT);
      {
         auto model_manager_button = S.Id(ID_Type_ModelManagerButton).AddButton(XO("Open Model Manager"));
      }
      S.EndMultiColumn();

      S.StartMultiColumn(4, wxLEFT);
      {
         mTypeChoiceModelCtrl = S.Id(ID_Type_Model)
            .MinSize({ -1, -1 })
            .Validator<wxGenericValidator>(&m_modelSelectionChoice)
            .AddChoice(XXO("Model:"),
               Msgids(mGuiModelSelections.data(), mGuiModelSelections.size()));
      }
      S.EndMultiColumn();

      S.StartMultiColumn(4, wxLEFT);
      {
         mTypeChoiceModeCtrl = S.Id(ID_Type_Mode)
            .MinSize({ -1, -1 })
            .Validator<wxGenericValidator>(&m_modeSelectionChoice)
            .AddChoice(XXO("Mode:"),
               Msgids(mGuiModeSelections.data(), mGuiModeSelections.size()));

         mTypeChoiceLanguageCtrl = S.Id(ID_Type_Language)
            .MinSize({ -1, -1 })
            .Validator<wxGenericValidator>(&m_languageSelectionChoice)
            .AddChoice(XXO("Source Language:"),
               Msgids(mGuiLanguageSelections.data(), mGuiLanguageSelections.size()));
      }
      S.EndMultiColumn();

      // Voice activity detection (basic option)
      S.StartMultiColumn(2, wxLEFT);
      {
         const bool vad_installed = !FindInstalledVadModelPath().empty();
         if (!vad_installed)
            mUseVad = false;

         mUseVadCheckbox = S.Id(ID_Type_UseVad)
            .AddCheckBox(XXO("Use Voice Activity Detection:"), mUseVad);
         if (!vad_installed)
         {
            mUseVadCheckbox->Enable(false);
            mUseVadCheckbox->SetToolTip(_("No VAD model is installed. See the 'Voice Activity Detection' section of the Model Manager."));
         }
         else
         {
            mUseVadCheckbox->SetToolTip(_("Detect speech segments first, and transcribe each one separately. Labels are placed at the detected speech boundaries."));
         }
      }
      S.EndMultiColumn();

      //advanced options
      S.StartMultiColumn(2, wxLEFT);
      {
         mShowAdvancedOptionsCheckbox = S.Id(ID_Type_AdvancedCheckbox).AddCheckBox(XXO("&Advanced Options"), mbAdvanced);
      }
      S.EndMultiColumn();

      S.StartMultiColumn(2, wxLEFT);
      {
         mInitialPromptCtrl = S.Style(wxTE_LEFT)
            .AddTextBox(XXO("Initial Prompt:"), wxString(mInitialPrompt), 30);

         advancedSizer = mInitialPromptCtrl->GetContainingSizer();

         mHotwordsCtrl = S.Style(wxTE_LEFT)
            .AddTextBox(XXO("Hotwords:"), wxString(mHotwords), 30);

         mVadMaxEndSilenceCtrl = S.Name(XO("VAD End Silence (ms)"))
            .Validator<IntegerValidator<int>>(&mVadMaxEndSilenceMs,
               NumValidatorStyle::DEFAULT,
               100,
               5000)
            .AddTextBox(XO("VAD End Silence (ms):"), L"", 12);

         mVadMaxSegmentCtrl = S.Name(XO("VAD Max Segment (ms)"))
            .Validator<IntegerValidator<int>>(&mVadMaxSegmentMs,
               NumValidatorStyle::DEFAULT,
               1000,
               30000)
            .AddTextBox(XO("VAD Max Segment (ms):"), L"", 12);

         mVadThresholdCtrl = S.Name(XO("VAD Speech/Noise Threshold"))
            .Validator<FloatingPointValidator<float>>(
               2, &mVadSpeechNoiseThreshold,
               NumValidatorStyle::NO_TRAILING_ZEROES,
               0.0f,
               1.0f)
            .AddTextBox(XO("VAD Speech/Noise Threshold:"), L"", 12);

         // The VAD parameters only apply when VAD is enabled.
         mUseVadCheckbox->Bind(wxEVT_CHECKBOX, [this](wxCommandEvent&) { UpdateVadControlsEnabled(); });
         UpdateVadControlsEnabled();
      }
      S.EndMultiColumn();

   }
   S.EndVerticalLay();

   show_or_hide_advanced_options();

   return nullptr;
}

