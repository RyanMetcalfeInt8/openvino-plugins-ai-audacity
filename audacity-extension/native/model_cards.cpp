// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "model_cards.h"

// The model cards are HTML strings defined (not just declared) by this header, so it must be included from exactly
// this one source file.
#include "model_md_card_info.h"

namespace openvino_audacity
{
namespace
{
struct Card
{
   std::string_view key;
   const char *html;
};

// One row per variable in model_md_card_info.h. The key is the "info_key" of the download manifest.
// If a model is added, add its row here (test: tools/catalog_test checks that every selectable model has a card).
const Card CARDS[] = {
   {"music_restoration_apollo_mp3_jusperlee", music_restoration_apollo_mp3_jusperlee},
   {"music_restoration_apollo_universal_lew", music_restoration_apollo_universal_lew},
   {"music_separation_demucs_v4", music_separation_demucs_v4},
   {"music_separation_demucs_v4_6s", music_separation_demucs_v4_6s},
   {"music_separation_demucs_v4_ft_bass", music_separation_demucs_v4_ft_bass},
   {"music_separation_demucs_v4_ft_drums", music_separation_demucs_v4_ft_drums},
   {"music_separation_demucs_v4_ft_other", music_separation_demucs_v4_ft_other},
   {"music_separation_demucs_v4_ft_vocals", music_separation_demucs_v4_ft_vocals},
   {"music_separation_mel_crowd_aufr33_viperx", music_separation_mel_crowd_aufr33_viperx},
   {"music_separation_mel_vocals_kimberley_jenson", music_separation_mel_vocals_kimberley_jenson},
   {"music_separation_msdx23c_drum_sep_jarredou", music_separation_msdx23c_drum_sep_jarredou},
   {"noise_suppression_deepfilternet2", noise_suppression_deepfilternet2},
   {"noise_suppression_deepfilternet3", noise_suppression_deepfilternet3},
   {"noise_suppression_denseunet", noise_suppression_denseunet},
   {"reverb_removal_mel_band_dereverb_mono_anvuew", reverb_removal_mel_band_dereverb_mono_anvuew},
   {"speech_to_text_whisper", speech_to_text_whisper},
   {"super_resolution_basic_general", super_resolution_basic_general},
   {"super_resolution_speech", super_resolution_speech},
   {"text_to_speech_kokoro_82m", text_to_speech_kokoro_82m},
   {"voice_activity_detection_fsmn_vad", voice_activity_detection_fsmn_vad},
};
} // namespace

std::string_view modelCardHtml(std::string_view infoKey)
{
   for (const Card &card : CARDS)
   {
      if (card.key == infoKey)
      {
         return card.html;
      }
   }
   return {};
}
} // namespace openvino_audacity
