# Copyright (C) 2023 Intel Corporation
# SPDX-License-Identifier: GPL-3.0-only

set( TARGET mod-openvino )

find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenVINOGenAI REQUIRED)

# Voice Activity Detection for Speech-to-Text uses an experimental OpenVINO GenAI API (ov::genai::VAD) that is not in the
# released or nightly GenAI builds yet. Off by default: the VAD code isn't compiled and the dialog greys out the VAD check
# box. Turn it on with a GenAI build that has openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp.
option(OPENVINO_GENAI_ENABLE_VAD "Build Voice Activity Detection support (needs an OpenVINO GenAI with the VAD API)" OFF)

#for musicgen
#whether ITT is enabled or not, include ittutils.
# This allows the project source files to unconditionally include <ittutils.h>
# That header file will implement the preprocessor logic to *actually* enable ITT or not.
include_directories( ittutils )
# the shared core includes its headers as <dsp/stft.h>, relative to this folder
include_directories( ${CMAKE_CURRENT_SOURCE_DIR} )

set( NOISE_SUPPRESSION_SOURCES
      OVNoiseSuppression.cpp
      OVNoiseSuppression.h
      noise_suppression/noise_suppression_model.h
      noise_suppression/noise_suppression_omz_model.h
      noise_suppression/noise_suppression_omz_model.cpp
      noise_suppression/noise_suppression_df_model.h
      noise_suppression/noise_suppression_df_model.cpp
      noise_suppression/denseunet.cpp
      noise_suppression/denseunet.h
      noise_suppression/deepfilternet/deepfilter.cpp
      noise_suppression/deepfilternet/deepfilter.h
      noise_suppression/deepfilternet/dfnet_model.h
      noise_suppression/deepfilternet/dfnet_model.cpp
)

include_directories(noise_suppression)
include_directories(noise_suppression/deepfilternet)

set( AUDIO_SR_SOURCES
     OVAudioSR.cpp
     OVAudioSR.h
     audio_sr/audiosr_common.h
     audio_sr/audiosr_runner.cpp
     audio_sr/audiosr_runner.h
     audio_sr/autoencoder.cpp
     audio_sr/autoencoder.h
     audio_sr/ddim_sampler.cpp
     audio_sr/ddim_sampler.h
     audio_sr/ddpm_latent_diffusion.cpp
     audio_sr/ddpm_latent_diffusion.h
     audio_sr/audio_sr.h
     audio_sr/audio_sr.cpp
)

include_directories(audio_sr)

set( DEMIX_SOURCES
     demix/demix.cpp
     demix/demix.h
     demix/demix_models.cpp
     demix/demix_models.h
     demix/htdemucs.cpp
     demix/htdemucs.h
     demix/mel_band_roformer.cpp
     demix/mel_band_roformer.h
     demix/apollo.h
     demix/apollo.cpp
     demix/mdx23c.h
     demix/mdx23c.cpp
)

set( SOURCES
      ${NOISE_SUPPRESSION_SOURCES}
      ${AUDIO_SR_SOURCES}
      ${DEMIX_SOURCES}
      utils/openvino_utils.h
      dsp/fft.h
      dsp/iir.h
      dsp/stft.h
      OVDemixerEffect.cpp
      OVDemixerEffect.h
      OVMusicSeparation.cpp
      OVMusicSeparation.h
      OVReverbRemoval.cpp
      OVReverbRemoval.h
      OVMusicRestoration.cpp
      OVMusicRestoration.h
      speech_to_text/asr_runner.cpp
      speech_to_text/asr_runner.h
      text_to_speech/tts.cpp
      text_to_speech/tts.h
      OVTextToSpeechGenAI.cpp
      OVTextToSpeechGenAI.h
      OVSpeechToTextGenAI.cpp
      OVSpeechToTextGenAI.h
      OpenVINO.cpp
      OpenVINOPluginPrefs.h
      OpenVINOPluginPrefs.cpp
      OVStringUtils.h
      OVModelManagerUI.h
      OVModelManagerUI.cpp
      OVModelManager.h
      OVModelManager.cpp
      OVModelManagerPopulation.cpp
      model_manager/http_client.cpp
      model_manager/http_client.h
      model_manager/model_downloader.cpp
      model_manager/model_downloader.h
      model_manager/model_store.cpp
      model_manager/model_store.h
      model_manager/path_utils.h
      model_manager/sha256.cpp
      model_manager/sha256.h
      model_download_manifest_info.h
      model_md_card_info.h
)

set( LIBRARIES
   PRIVATE
      Audacity
      openvino::runtime
      openvino::genai
)

# Model downloads use the same HTTP backend as the Audacity 4 extension (model_manager/http_client.h): WinHTTP on Windows,
# not Audacity's lib-network-manager. Other platforms have no backend yet, and the Model Manager's install button is
# disabled there (models can be copied into the model folder by hand).
if(WIN32)
   list(APPEND SOURCES model_manager/http_winhttp.cpp)
   list(APPEND LIBRARIES winhttp)
endif()

audacity_module( ${TARGET} "${SOURCES}" "${LIBRARIES}" "" "" )

if(OPENVINO_GENAI_ENABLE_VAD)
   target_compile_definitions(${TARGET} PRIVATE OPENVINO_GENAI_ENABLE_VAD=1)
endif()

if(MSVC)
   target_compile_options(${TARGET} PRIVATE
   /analyze /sdl /Gy /DYNAMICBASE /GS /D_SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING /D_CRT_SECURE_NO_WARNINGS
   )
endif()


