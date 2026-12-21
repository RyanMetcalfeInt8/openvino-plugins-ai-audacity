// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "model_catalog.h"

#include <algorithm>
#include <stdexcept>

namespace openvino_audacity
{
namespace
{
const std::vector<ModelDefinition> &definitions()
{
   static const std::vector<ModelDefinition> result{
      {"noise-suppression",
       "deepfilternet2",
       "DeepFilterNet2",
       "noise_suppression/deepfilternet2",
       {"df_dec.bin", "df_dec.xml", "enc.bin", "enc.xml", "erb_dec.bin", "erb_dec.xml"}},
      {"noise-suppression",
       "deepfilternet3",
       "DeepFilterNet3",
       "noise_suppression/deepfilternet3",
       {"df_dec.bin", "df_dec.xml", "enc.bin", "enc.xml", "erb_dec.bin", "erb_dec.xml"}},
      {"noise-suppression",
       "denseunet",
       "DenseUNet",
       "noise_suppression/denseunet",
       {"noise-suppression-denseunet-ll-0001.xml", "noise-suppression-denseunet-ll-0001.bin"}},

      {"music-separation",
       "demucs-v4",
       "Demucs v4",
       "stem_separation/htdemucs_v4",
       {"htdemucs_fwd.xml", "htdemucs_fwd.bin"}},
      {"music-separation",
       "demucs-v4-ft-drums",
       "Demucs v4 FT Drums",
       "stem_separation/htdemucs_v4_ht_drums",
       {"htdemucs_fwd.xml", "htdemucs_fwd.bin"}},
      {"music-separation",
       "demucs-v4-ft-bass",
       "Demucs v4 FT Bass",
       "stem_separation/htdemucs_v4_ht_bass",
       {"htdemucs_fwd.xml", "htdemucs_fwd.bin"}},
      {"music-separation",
       "demucs-v4-ft-other",
       "Demucs v4 FT Other Instruments",
       "stem_separation/htdemucs_v4_ht_other",
       {"htdemucs_fwd.xml", "htdemucs_fwd.bin"}},
      {"music-separation",
       "demucs-v4-ft-vocals",
       "Demucs v4 FT Vocals",
       "stem_separation/htdemucs_v4_ht_vocals",
       {"htdemucs_fwd.xml", "htdemucs_fwd.bin"}},
      {"music-separation",
       "demucs-v4-6s",
       "Demucs v4 6s",
       "stem_separation/htdemucs_v4_6s",
       {"htdemucs_fwd.xml", "htdemucs_fwd.bin"}},
      {"music-separation",
       "melband-vocals",
       "MelBandRoformer Vocals (@KimberleyJensen)",
       "stem_separation/melband_roformer_kimberley_jenson",
       {"mel_band_pre.xml", "mel_band_pre.bin", "mel_band_post.xml", "mel_band_post.bin", "mel_band_fwd.xml",
        "mel_band_fwd.bin"}},
      {"music-separation",
       "melband-crowd",
       "MelBandRoformer Crowd (@aufr33, @viperx)",
       "stem_separation/melband_roformer_crowd",
       {"mel_band_pre.xml", "mel_band_pre.bin", "mel_band_post.xml", "mel_band_post.bin", "mel_band_fwd.xml",
        "mel_band_fwd.bin"}},
      {"music-separation",
       "mdx23c-drums",
       "MDX23C Drum Separation (@jarredou)",
       "stem_separation/drumsep_jarredou_mdx23c",
       {"mdx23c_fwd.xml", "mdx23c_fwd.bin"}},

      {"reverb-removal",
       "melband-dereverb",
       "MelBandRoformer Dereverb Mono (@anvuew)",
       "reverb_removal/mel_band_roformer_mono_anvuew",
       {"mel_band_pre.xml", "mel_band_pre.bin", "mel_band_post.xml", "mel_band_post.bin", "mel_band_fwd.xml",
        "mel_band_fwd.bin"}},

      {"music-restoration",
       "apollo-mp3",
       "Apollo MP3 Restore (@JusperLee)",
       "music_restoration/apollo_jusperlee",
       {"apollo_fwd.xml", "apollo_fwd.bin"}},
      {"music-restoration",
       "apollo-universal",
       "Apollo Universal Restore (@Lew)",
       "music_restoration/apollo_universal",
       {"apollo_fwd.xml", "apollo_fwd.bin"}},

      {"super-resolution",
       "basic",
       "Basic (General) (FP16)",
       "audiosr",
       {"audiosr_decoder.xml", "audiosr_decoder.bin", "audiosr_encoder.xml", "audiosr_encoder.bin", "mel_24000_cpu.raw",
        "post_quant_conv.xml", "post_quant_conv.bin", "quant_conv.xml", "quant_conv.bin", "vae_feature_extract.xml",
        "vae_feature_extract.bin", "vocoder.xml", "vocoder.bin", "basic/ddpm.xml", "basic/ddpm.bin"}},
      {"super-resolution",
       "speech",
       "Speech (FP16)",
       "audiosr",
       {"audiosr_decoder.xml", "audiosr_decoder.bin", "audiosr_encoder.xml", "audiosr_encoder.bin", "mel_24000_cpu.raw",
        "post_quant_conv.xml", "post_quant_conv.bin", "quant_conv.xml", "quant_conv.bin", "vae_feature_extract.xml",
        "vae_feature_extract.bin", "vocoder.xml", "vocoder.bin", "speech/ddpm.xml", "speech/ddpm.bin"}},

      {"speech-to-text", "base-fp16", "Whisper Base (FP16)", "speech_to_text/whisper-base-fp16-ov", {}},
      {"speech-to-text", "base-int8", "Whisper Base (INT8)", "speech_to_text/whisper-base-int8-ov", {}},
      {"speech-to-text", "base-int4", "Whisper Base (INT4)", "speech_to_text/whisper-base-int4-ov", {}},
      {"speech-to-text", "medium-fp16", "Whisper Medium (FP16)", "speech_to_text/whisper-medium-fp16-ov", {}},
      {"speech-to-text", "medium-int8", "Whisper Medium (INT8)", "speech_to_text/whisper-medium-int8-ov", {}},
      {"speech-to-text", "medium-int4", "Whisper Medium (INT4)", "speech_to_text/whisper-medium-int4-ov", {}},
      {"speech-to-text", "large-v2-fp16", "Whisper Large V2 (FP16)", "speech_to_text/whisper-large-v2-fp16-ov", {}},
      {"speech-to-text", "large-v2-int8", "Whisper Large V2 (INT8)", "speech_to_text/whisper-large-v2-int8-ov", {}},
      {"speech-to-text", "large-v2-int4", "Whisper Large V2 (INT4)", "speech_to_text/whisper-large-v2-int4-ov", {}},
      {"speech-to-text", "large-v3-fp16", "Whisper Large V3 (FP16)", "speech_to_text/whisper-large-v3-fp16-ov", {}},
      {"speech-to-text", "large-v3-int8", "Whisper Large V3 (INT8)", "speech_to_text/whisper-large-v3-int8-ov", {}},
      {"speech-to-text", "large-v3-int4", "Whisper Large V3 (INT4)", "speech_to_text/whisper-large-v3-int4-ov", {}},
      {"speech-to-text",
       "distil-large-v3-fp16",
       "Distil-Whisper Large V3 (FP16)",
       "speech_to_text/distil-whisper-large-v3-fp16-ov",
       {}},
      {"speech-to-text",
       "distil-large-v3-int8",
       "Distil-Whisper Large V3 (INT8)",
       "speech_to_text/distil-whisper-large-v3-int8-ov",
       {}},
      {"speech-to-text",
       "distil-large-v3-int4",
       "Distil-Whisper Large V3 (INT4)",
       "speech_to_text/distil-whisper-large-v3-int4-ov",
       {}},
      {"speech-to-text", "large-v3-turbo-fp16", "Whisper Large V3 Turbo (FP16)", "speech_to_text/whisper-large-v3-turbo-fp16-ov", {}},
      {"speech-to-text", "large-v3-turbo-int8", "Whisper Large V3 Turbo (INT8)", "speech_to_text/whisper-large-v3-turbo-int8-ov", {}},
      {"speech-to-text", "large-v3-turbo-int4", "Whisper Large V3 Turbo (INT4)", "speech_to_text/whisper-large-v3-turbo-int4-ov", {}},

      {"text-to-speech",
       "kokoro-82m",
       "Kokoro-82M",
       "text_to_speech/ov_Kokoro-82M",
       {"openvino_model.xml", "openvino_model.bin", "config.json", "voices/af_heart.bin"}},

      {"voice-activity-detection",
       "fsmn-vad",
       "FSMN-VAD",
       "voice_activity_detection/fsmn-vad-ov",
       {"config.json", "openvino_model.xml", "openvino_model.bin", "am.mvn"}},
   };

   static const std::vector<std::string_view> whisperFiles{"added_tokens.json",
                                                           "config.json",
                                                           "generation_config.json",
                                                           "normalizer.json",
                                                           "openvino_decoder_model.bin",
                                                           "openvino_decoder_model.xml",
                                                           "openvino_detokenizer.bin",
                                                           "openvino_detokenizer.xml",
                                                           "openvino_encoder_model.bin",
                                                           "openvino_encoder_model.xml",
                                                           "openvino_tokenizer.bin",
                                                           "openvino_tokenizer.xml",
                                                           "preprocessor_config.json",
                                                           "special_tokens_map.json",
                                                           "tokenizer.json",
                                                           "tokenizer_config.json",
                                                           "vocab.json"};

   static const std::vector<ModelDefinition> completed = [&]
   {
      auto models = result;
      for (auto &model : models)
      {
         if (model.effect == "speech-to-text")
         {
            model.requiredFiles = whisperFiles;
         }
      }
      return models;
   }();
   return completed;
}

bool isInstalled(const std::filesystem::path &path, const ModelDefinition &definition)
{
   return std::all_of(definition.requiredFiles.begin(), definition.requiredFiles.end(), [&](std::string_view file)
                      { return std::filesystem::is_regular_file(path / std::filesystem::u8path(std::string(file))); });
}
} // namespace

std::vector<InstalledModel> installedModels(std::string_view effect, std::string_view root)
{
   std::vector<InstalledModel> result;
   if (root.empty())
   {
      return result;
   }

   const auto base = std::filesystem::u8path(std::string(root));
   for (const auto &definition : definitions())
   {
      if (definition.effect != effect)
      {
         continue;
      }
      const auto path = base / std::filesystem::u8path(std::string(definition.relativePath));
      if (isInstalled(path, definition))
      {
         result.push_back({&definition, path});
      }
   }
   return result;
}

InstalledModel installedModel(std::string_view effect, std::string_view root, std::string_view token)
{
   const auto models = installedModels(effect, root);
   const auto found = std::find_if(models.begin(), models.end(),
                                   [&](const InstalledModel &model) { return model.definition->token == token; });
   if (found == models.end())
   {
      throw std::runtime_error("The selected model is not installed");
   }
   return *found;
}
} // namespace openvino_audacity
