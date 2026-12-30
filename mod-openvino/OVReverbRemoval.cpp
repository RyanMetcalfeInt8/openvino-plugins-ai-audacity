// Copyright (C) 2023 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "OVReverbRemoval.h"
#include "WaveTrack.h"
#include "EffectOutputTracks.h"
#include "effects/EffectEditor.h"
#include <math.h>
#include <iostream>
#include <wx/log.h>

#include "ViewInfo.h"
#include "TimeWarper.h"
#include "LoadEffects.h"

#include <wx/intl.h>
#include <wx/valgen.h>
#include <wx/checkbox.h>
#include <wx/sizer.h>

#include "ShuttleGui.h"
#include <wx/choice.h>
#include "FileNames.h"
#include "CodeConversions.h"
#include <future>

#include "widgets/valnum.h"

#include "OVStringUtils.h"
#include <openvino/openvino.hpp>
#include "OVModelManager.h"
#include "OVModelManagerUI.h"

#include "demix/demix.h"
#include "demix/htdemucs.h"
#include "demix/mel_band_roformer.h"

const ComponentInterfaceSymbol EffectOVReverbRemoval::Symbol{ XO("Reverb Removal") };

namespace { BuiltinEffectsModule::Registration< EffectOVReverbRemoval > reg; }


EffectOVReverbRemoval::EffectOVReverbRemoval()
{

}

EffectOVReverbRemoval::~EffectOVReverbRemoval()
{

}

// ComponentInterface implementation
ComponentInterfaceSymbol EffectOVReverbRemoval::GetSymbol() const
{
   return Symbol;
}

TranslatableString EffectOVReverbRemoval::GetDescription() const
{
   return XO("Removes reverberation from spoken audio or vocals");
}

const std::string EffectOVReverbRemoval::ModelManagerName() const
{
   return OVModelManager::ReverbRemovalName();
}

std::unordered_map<std::string, EffectOVDemixerEffect::SeparationModeEntry> EffectOVReverbRemoval::GetModelMap()
{
   return BuildModelMap(OVModelManager::ReverbRemovalName());
}
