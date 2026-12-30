// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "demix_job.h"
#include "model_manager/path_utils.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "audio.h"
#include "demix/demix.h"
#include "demix/demix_models.h"
#include "dispatch.h"
#include "job.h"
#include "model_catalog.h"

namespace openvino_audacity
{
namespace
{
constexpr double DEMIX_RATE = 44100.0;

const ov_demix::ModelSpec &demixSpec(std::string_view token)
{
   const auto *spec = ov_demix::FindModelSpec(std::string(token));
   if (!spec)
   {
      throw std::invalid_argument("Unsupported demixing model");
   }
   return *spec;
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
      const auto &spec = demixSpec(mModel.definition->token);
      if (mMode == "instrumental" && spec.instrumental_stem < 0)
      {
         throw std::invalid_argument("The selected model does not support instrumental output");
      }
      if (spec.only_instrumental && mMode != "instrumental")
      {
         throw std::invalid_argument("The selected model supports only crowd removal");
      }
   }

   void run() override
   {
      const auto &spec = demixSpec(mModel.definition->token);
      const std::string device = mDevice;
      auto model = ov_demix::CreateModel(spec, toUtf8(mModel.path), device, mCache);
      if (cancelled())
      {
         return;
      }

      ov_demix::AudioTrack input{mInput->samples[0], mInput->channelCount == 2 ? mInput->samples[1] : nullptr};
      auto stems = ov_demix::SeparateStems(model, spec, input, mMode == "instrumental", mOverlaps, reportProgress, this);
      if (cancelled())
      {
         return;
      }
      for (const auto &stem : stems)
      {
         addStem(stem.label, stem.track);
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

} // namespace

double demixSampleRate()
{
   return DEMIX_RATE;
}

std::string demixModeError(std::string_view effect, std::string_view model, std::string_view mode)
{
   (void)effect;
   const auto *spec = ov_demix::FindModelSpec(std::string(model));
   if (!spec)
   {
      return "Unsupported demixing model";
   }
   if (mode == "instrumental" && spec->instrumental_stem < 0)
   {
      return "The selected model does not support instrumental output";
   }
   if (mode != "instrumental" && spec->only_instrumental)
   {
      return "The selected model supports only crowd removal";
   }
   return {};
}

Job *createDemixJob(std::shared_ptr<AudioData> input, const std::string &effect, const std::string &root,
                    const std::string &model, const std::string &device, const std::string &cacheFolder,
                    bool cacheEnabled, int overlaps, const std::string &mode)
{
   const std::string cache = cacheEnabled && device != "CPU" ? cacheFolder : std::string{};
   return new DemixJob(std::move(input), effect, installedModel(effect, root, model), device, cache, overlaps, mode);
}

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
      const auto *spec = ov_demix::FindModelSpec(std::string(model->token));
      if (!spec)
      {
         continue;
      }
      std::vector<std::string> stems;
      for (const auto &stem : spec->stems)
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
      if (!spec->only_instrumental)
      {
         add("all", stems);
      }
      if (spec->instrumental_stem >= 0)
      {
         add("instrumental", {spec->stems.at(static_cast<size_t>(spec->instrumental_stem)), spec->instrumental_name});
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
   return EXT_STATUS_UNKNOWN_CALL;
}
} // namespace openvino_audacity
