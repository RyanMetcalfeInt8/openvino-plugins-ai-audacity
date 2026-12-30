// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// What the demixing effects (Music Separation, Reverb Removal, Music Restoration) know about each model, and the
// orchestration around ov_demix::Demix that is the same for every host (Audacity 3, Audacity 4): which network a model
// needs, what its output stems are called, and how an 'instrumental' result is made. No Audacity types in here.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "demix.h"

namespace ov_demix
{
    enum class ModelFamily
    {
        HTDemucs,
        MelBandRoformer,
        MDX23C,
        Apollo
    };

    struct ModelSpec
    {
        // Model Manager's model id (model_downloads/manifests), and its effect ("Music Separation", ...).
        std::string model_id;
        std::string effect;

        ModelFamily family = ModelFamily::HTDemucs;

        // MelBandRoformer only: pad the signal with zeros instead of reflecting it.
        bool zero_pad = false;

        // One label per output stem of the network, in order. An empty label means that the stem isn't offered (for example
        // the 'fine-tuned' Demucs models only make one useful stem).
        std::vector<std::string> stems;

        // The stem that the 'instrumental' mode subtracts from the input, or -1 if the model has no such mode.
        int instrumental_stem = -1;
        std::string instrumental_name = "Instrumental";

        // The model only makes sense in 'instrumental' mode (e.g. crowd removal).
        bool only_instrumental = false;
    };

    // nullptr if the model is not a demixing model.
    const ModelSpec* FindModelSpec(const std::string& model_id);

    // All the models of an effect, in the order of the table.
    std::vector<const ModelSpec*> ModelSpecsForEffect(const std::string& effect);

    // Loads the network. 'model_dir' is the model's installation folder; 'cache_dir' may be empty.
    std::shared_ptr<DemixModel> CreateModel(const ModelSpec& spec, const std::string& model_dir, const std::string& device,
        const std::string& cache_dir);

    struct LabeledStem
    {
        std::string label;
        AudioTrack track;
    };

    // Separates 'input' (a mono signal has a null second channel). With instrumental == false it returns the offered stems
    // (see ModelSpec::stems). With instrumental == true it returns the 'instrumental_stem' and the input minus that stem
    // (named instrumental_name), and 'input' is overwritten with that difference. Returns {} if 'progress' returned false.
    // Throws if the model can't do what was asked.
    std::vector<LabeledStem> SeparateStems(const std::shared_ptr<DemixModel>& model,
        const ModelSpec& spec,
        AudioTrack& input,
        bool instrumental,
        int num_overlap = 2,
        ProgressUpdate progress = nullptr,
        void* progress_user = nullptr);
}
