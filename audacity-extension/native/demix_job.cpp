// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "demix_job.h"
#include "path_utils.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "audio.h"
#include "demix/apollo.h"
#include "demix/demix.h"
#include "demix/htdemucs.h"
#include "demix/mdx23c.h"
#include "demix/mel_band_roformer.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"

namespace openvino_audacity
{
namespace
{
constexpr double DEMIX_RATE = 44100.0;

struct DemixDefinition
{
   std::vector<std::string> stems;
   int instrumentalStem = -1;
   std::string instrumentalName = "Instrumental";
   bool onlyInstrumental = false;
};

DemixDefinition demixDefinition(std::string_view effect, std::string_view token)
{
   if (effect == "reverb-removal")
   {
      if (token == "reverb_removal_mel_band_roformer_mono_anvuew")
      {
         return {{"No Reverb"}, 0, "Only Reverb"};
      }
      throw std::invalid_argument("Unsupported reverb removal model");
   }
   if (effect == "music-restoration")
   {
      if (token == "music_restoration_apollo_mp3_jusperlee" || token == "music_restoration_apollo_universal_lew")
      {
         return {{"Restored"}};
      }
      throw std::invalid_argument("Unsupported music restoration model");
   }
   if (effect != "music-separation")
   {
      throw std::invalid_argument("Unsupported demixing effect");
   }
   if (token == "music_separation_demucs_v4")
   {
      return {{"Drums", "Bass", "Others", "Vocals"}, 3};
   }
   if (token == "music_separation_demucs_v4_ft_drums")
   {
      return {{"Drums", {}, {}, {}}, 0};
   }
   if (token == "music_separation_demucs_v4_ft_bass")
   {
      return {{{}, "Bass", {}, {}}, 1};
   }
   if (token == "music_separation_demucs_v4_ft_other")
   {
      return {{{}, {}, "Other Instruments", {}}, 2};
   }
   if (token == "music_separation_demucs_v4_ft_vocals")
   {
      return {{{}, {}, {}, "Vocals"}, 3};
   }
   if (token == "music_separation_demucs_v4_6s")
   {
      return {{"Drums", "Bass", "Others", "Vocals", "Guitar", "Piano"}, 3};
   }
   if (token == "music_separation_mel_vocals_kimberley_jenson")
   {
      return {{"Vocals"}, 0};
   }
   if (token == "music_separation_mel_crowd_aufr33_viperx")
   {
      return {{"Crowd"}, 0, "No Crowd", true};
   }
   if (token == "music_separation_msdx23c_drum_sep_jarredou")
   {
      return {{"Kick", "Snare", "Toms", "Hi-hat", "Cymbals"}};
   }
   throw std::invalid_argument("Unsupported demixing model");
}

std::shared_ptr<ov_demix::DemixModel> makeModel(std::string_view effect, const InstalledModel &model,
                                                const std::string &device, const std::string &cache)
{
   const auto token = model.definition->token;
   const std::string path = toUtf8(model.path);
   if (token.find("_demucs_") != std::string_view::npos)
   {
      return std::make_shared<ov_demix::HTDemucs>(path, device, cache);
   }
   if (token.find("_mel_") != std::string_view::npos)
   {
      const auto padding =
         effect == "reverb-removal" ? ov_demix::DemixModel::PadMode::Constant0 : ov_demix::DemixModel::PadMode::Reflect;
      return std::make_shared<ov_demix::MelBandRoformer>(path, device, cache, padding);
   }
   if (token == "music_separation_msdx23c_drum_sep_jarredou")
   {
      return std::make_shared<ov_demix::MDX23C>(path, device, cache);
   }
   if (token.find("_apollo_") != std::string_view::npos)
   {
      return std::make_shared<ov_demix::Apollo>(path, device, cache);
   }
   throw std::invalid_argument("Unsupported demixing model");
}

class DemixJob final : public Job
{
 public:
   DemixJob(std::shared_ptr<AudioData> input, std::string effect, InstalledModel model, std::string device,
            std::string cache, int overlaps, std::string mode)
       : mInput(std::move(input)), mEffect(std::move(effect)), mModel(std::move(model)), mDevice(std::move(device)),
         mCache(std::move(cache)), mOverlaps(overlaps), mMode(std::move(mode))
   {
      if (!mInput || !mModel.definition || mInput->sampleRate != DEMIX_RATE || mDevice.empty() || mOverlaps < 1 ||
          mOverlaps > 8 || (mMode != "all" && mMode != "instrumental"))
      {
         throw std::invalid_argument("Invalid demixing job");
      }
      const auto definition = demixDefinition(mEffect, mModel.definition->token);
      if (mMode == "instrumental" && definition.instrumentalStem < 0)
      {
         throw std::invalid_argument("The selected model does not support instrumental output");
      }
      if (definition.onlyInstrumental && mMode != "instrumental")
      {
         throw std::invalid_argument("The selected model supports only crowd removal");
      }
   }

   void run() override
   {
      auto model = makeModel(mEffect, mModel, mDevice, mCache);
      if (cancelled())
      {
         return;
      }

      ov_demix::AudioTrack input{mInput->samples[0], mInput->channelCount == 2 ? mInput->samples[1] : nullptr};
      auto stems = ov_demix::Demix(model, input, mOverlaps, reportProgress, this);
      if (cancelled())
      {
         return;
      }

      const auto definition = demixDefinition(mEffect, mModel.definition->token);
      if (stems.size() != definition.stems.size())
      {
         throw std::runtime_error("Demixing returned an unexpected number of stems");
      }

      if (mMode == "instrumental")
      {
         const auto &target = stems.at(static_cast<size_t>(definition.instrumentalStem));
         ov_demix::GenerateInstrumental(target, input);
         addStem(definition.stems.at(static_cast<size_t>(definition.instrumentalStem)), target);
         addStem(definition.instrumentalName, input);
      }
      else
      {
         for (size_t index = 0; index < stems.size(); ++index)
         {
            if (!definition.stems[index].empty())
            {
               addStem(definition.stems[index], stems[index]);
            }
         }
      }
      setProgress(1.0);
   }

 private:
   static bool reportProgress(double progress, void *context)
   {
      auto &job = *static_cast<DemixJob *>(context);
      job.setProgress(progress);
      return !job.cancelled();
   }

   void addStem(std::string name, const ov_demix::AudioTrack &stem)
   {
      if (!stem.first || (mInput->channelCount == 2 && !stem.second))
      {
         throw std::runtime_error("Demixing returned invalid audio");
      }
      auto audio = std::make_shared<AudioData>(mInput->channelCount, DEMIX_RATE);
      audio->samples[0] = stem.first;
      if (mInput->channelCount == 2)
      {
         audio->samples[1] = stem.second;
      }
      addOutput(std::move(name), std::move(audio));
   }

   std::shared_ptr<AudioData> mInput;
   std::string mEffect;
   InstalledModel mModel;
   std::string mDevice;
   std::string mCache;
   int mOverlaps = 2;
   std::string mMode;
};

std::shared_ptr<AudioData> audioDataArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   return nativeObject<NativeAudio>(argument(args, count, index, EXT_VALUE_OBJECT).as_object, NativeObject::Kind::Audio)
      .data();
}
} // namespace

namespace
{
std::string join(const std::vector<std::string> &names)
{
   std::string text;
   for (const auto &name : names)
   {
      text += (text.empty() ? "" : ", ") + name;
   }
   return text;
}

// The separation modes a model supports, with labels that say what comes out, like "(2 Stem) Vocals, Instrumental".
// `mode` is the token of the "mode" parameter ("all" or "instrumental"). The model is given by its display name.
std::string demixModesJson(std::string_view modelName)
{
   for (const ModelDefinition *model : allKnownModels())
   {
      if (model->name != modelName || (model->effect != "music-separation" && model->effect != "reverb-removal"))
      {
         continue;
      }
      DemixDefinition definition;
      try
      {
         definition = demixDefinition(model->effect, model->token);
      }
      catch (const std::exception &)
      {
         continue;
      }
      std::vector<std::string> stems;
      for (const auto &stem : definition.stems)
      {
         if (!stem.empty())
         {
            stems.push_back(stem);
         }
      }
      std::string json = "[";
      auto add = [&](const char *mode, const std::vector<std::string> &names) {
         json += std::string(json.size() > 1 ? "," : "") + "{\"mode\":\"" + mode + "\",\"label\":\"(" +
                 std::to_string(names.size()) + " Stem) " + join(names) + "\"}";
      };
      if (!definition.onlyInstrumental)
      {
         add("all", stems);
      }
      if (definition.instrumentalStem >= 0)
      {
         add("instrumental", {definition.stems.at(static_cast<size_t>(definition.instrumentalStem)),
                              definition.instrumentalName});
      }
      return json + "]";
   }
   return "[]";
}
} // namespace

int32_t dispatchDemixJob(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (call == "demix.modes")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnString(result, demixModesJson(stringArgument(args, count, 0)));
      return EXT_STATUS_OK;
   }
   if (call == "demix.create")
   {
      if (count != 9)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const std::string effect(stringArgument(args, count, 1));
      const std::string root(stringArgument(args, count, 2));
      const std::string token(stringArgument(args, count, 3));
      const std::string device(stringArgument(args, count, 4));
      const std::string cacheFolder(stringArgument(args, count, 5));
      const bool cacheEnabled = boolArgument(args, count, 6);
      const double overlapsValue = numberArgument(args, count, 7);
      if (std::trunc(overlapsValue) != overlapsValue)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const std::string mode(stringArgument(args, count, 8));
      const std::string cache = cacheEnabled && device != "CPU" ? cacheFolder : std::string{};
      returnObject(result, new DemixJob(audioDataArgument(args, count, 0), effect, installedModel(effect, root, token),
                                        device, cache, static_cast<int>(overlapsValue), mode));
      return EXT_STATUS_OK;
   }
   return EXT_STATUS_UNKNOWN_CALL;
}
} // namespace openvino_audacity
