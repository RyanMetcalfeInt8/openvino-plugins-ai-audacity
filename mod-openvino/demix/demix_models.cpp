// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "demix_models.h"

#include "utils/perf_log.h"

#include <stdexcept>

#include "apollo.h"
#include "htdemucs.h"
#include "mdx23c.h"
#include "mel_band_roformer.h"

namespace ov_demix
{
    namespace
    {
        const std::vector<ModelSpec>& Table()
        {
            static const std::vector<ModelSpec> table = []
            {
                std::vector<ModelSpec> t;
                auto add = [&t](const char* effect, const char* id, ModelFamily family, std::vector<std::string> stems,
                                int instrumental_stem, const char* instrumental_name = "Instrumental",
                                bool only_instrumental = false, bool zero_pad = false)
                {
                    ModelSpec spec;
                    spec.model_id = id;
                    spec.effect = effect;
                    spec.family = family;
                    spec.stems = std::move(stems);
                    spec.instrumental_stem = instrumental_stem;
                    spec.instrumental_name = instrumental_name;
                    spec.only_instrumental = only_instrumental;
                    spec.zero_pad = zero_pad;
                    t.push_back(std::move(spec));
                };

                const char* sep = "Music Separation";
                add(sep, "music_separation_demucs_v4", ModelFamily::HTDemucs, { "Drums", "Bass", "Others", "Vocals" }, 3);
                add(sep, "music_separation_demucs_v4_ft_drums", ModelFamily::HTDemucs, { "Drums", "", "", "" }, 0);
                add(sep, "music_separation_demucs_v4_ft_bass", ModelFamily::HTDemucs, { "", "Bass", "", "" }, 1);
                add(sep, "music_separation_demucs_v4_ft_other", ModelFamily::HTDemucs, { "", "", "Other Instruments", "" }, 2);
                add(sep, "music_separation_demucs_v4_ft_vocals", ModelFamily::HTDemucs, { "", "", "", "Vocals" }, 3);
                add(sep, "music_separation_demucs_v4_6s", ModelFamily::HTDemucs,
                    { "Drums", "Bass", "Others", "Vocals", "Guitar", "Piano" }, 3);
                add(sep, "music_separation_mel_vocals_kimberley_jenson", ModelFamily::MelBandRoformer, { "Vocals" }, 0);
                add(sep, "music_separation_mel_crowd_aufr33_viperx", ModelFamily::MelBandRoformer, { "Crowd" }, 0, "No Crowd", true);
                add(sep, "music_separation_msdx23c_drum_sep_jarredou", ModelFamily::MDX23C,
                    { "Kick", "Snare", "Toms", "Hi-hat", "Cymbals" }, -1);

                add("Reverb Removal", "reverb_removal_mel_band_roformer_mono_anvuew", ModelFamily::MelBandRoformer,
                    { "No Reverb" }, 0, "Only Reverb", false, true);

                add("Music Restoration", "music_restoration_apollo_mp3_jusperlee", ModelFamily::Apollo, { "Restored" }, -1);
                add("Music Restoration", "music_restoration_apollo_universal_lew", ModelFamily::Apollo, { "Restored" }, -1);
                return t;
            }();
            return table;
        }
    }

    const ModelSpec* FindModelSpec(const std::string& model_id)
    {
        for (const auto& spec : Table())
        {
            if (spec.model_id == model_id)
            {
                return &spec;
            }
        }
        return nullptr;
    }

    std::vector<const ModelSpec*> ModelSpecsForEffect(const std::string& effect)
    {
        std::vector<const ModelSpec*> result;
        for (const auto& spec : Table())
        {
            if (spec.effect == effect)
            {
                result.push_back(&spec);
            }
        }
        return result;
    }

    std::shared_ptr<DemixModel> CreateModel(const ModelSpec& spec, const std::string& model_dir, const std::string& device,
        const std::string& cache_dir)
    {
        ov_perf::LoadScope load_scope("Demixing model " + spec.model_id + " [" + device + "]");
        switch (spec.family)
        {
        case ModelFamily::HTDemucs:
            return std::make_shared<HTDemucs>(model_dir, device, cache_dir);
        case ModelFamily::MelBandRoformer:
            return std::make_shared<MelBandRoformer>(model_dir, device, cache_dir,
                spec.zero_pad ? DemixModel::PadMode::Constant0 : DemixModel::PadMode::Reflect);
        case ModelFamily::MDX23C:
            return std::make_shared<MDX23C>(model_dir, device, cache_dir);
        case ModelFamily::Apollo:
            return std::make_shared<Apollo>(model_dir, device, cache_dir);
        }
        throw std::runtime_error("Unsupported demixing model: " + spec.model_id);
    }

    std::vector<LabeledStem> SeparateStems(const std::shared_ptr<DemixModel>& model,
        const ModelSpec& spec,
        AudioTrack& input,
        bool instrumental,
        int num_overlap,
        ProgressUpdate progress,
        void* progress_user)
    {
        if (instrumental && spec.instrumental_stem < 0)
        {
            throw std::invalid_argument("The selected model does not support instrumental output");
        }
        if (!instrumental && spec.only_instrumental)
        {
            throw std::invalid_argument("The selected model supports only the instrumental output");
        }

        auto stems = Demix(model, input, num_overlap, progress, progress_user);
        if (stems.empty())
        {
            return {};
        }
        if (stems.size() != spec.stems.size())
        {
            throw std::runtime_error("Expected Demix to return " + std::to_string(spec.stems.size()) + " stems, but it returned " +
                std::to_string(stems.size()));
        }

        std::vector<LabeledStem> result;
        if (instrumental)
        {
            const auto index = static_cast<size_t>(spec.instrumental_stem);
            GenerateInstrumental(stems[index], input);
            result.push_back({ spec.stems[index], stems[index] });
            result.push_back({ spec.instrumental_name, input });
        }
        else
        {
            for (size_t index = 0; index < stems.size(); ++index)
            {
                if (!spec.stems[index].empty())
                {
                    result.push_back({ spec.stems[index], std::move(stems[index]) });
                }
            }
        }
        return result;
    }
}
