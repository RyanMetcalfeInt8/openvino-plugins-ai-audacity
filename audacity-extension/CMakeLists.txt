# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: GPL-3.0-only

find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenVINOGenAI REQUIRED)
find_package(Torch REQUIRED)

add_library(openvino MODULE
    native/audio.cpp
    native/audio.h
    native/demix_job.cpp
    native/demix_job.h
    native/dispatch.cpp
    native/dispatch.h
    native/extension_api.h
    native/job.cpp
    native/job.h
    native/model_catalog.cpp
    native/model_catalog.h
    native/native_object.h
    native/noise_suppression.cpp
    native/noise_suppression.h
    native/super_resolution.cpp
    native/super_resolution.h
    native/text_to_speech.cpp
    native/text_to_speech.h
    native/whisper.cpp
    native/whisper.h
    ../mod-openvino/noise_suppression/deepfilternet/deepfilter.cpp
    ../mod-openvino/noise_suppression/deepfilternet/deepfilter.h
    ../mod-openvino/noise_suppression/deepfilternet/dfnet_model.cpp
    ../mod-openvino/noise_suppression/deepfilternet/dfnet_model.h
    ../mod-openvino/noise_suppression/deepfilternet/multiframe.cpp
    ../mod-openvino/noise_suppression/deepfilternet/multiframe.h
    ../mod-openvino/demix/demix.cpp
    ../mod-openvino/demix/demix.h
    ../mod-openvino/demix/apollo.cpp
    ../mod-openvino/demix/apollo.h
    ../mod-openvino/demix/htdemucs.cpp
    ../mod-openvino/demix/htdemucs.h
    ../mod-openvino/demix/mdx23c.cpp
    ../mod-openvino/demix/mdx23c.h
    ../mod-openvino/demix/mel_band_roformer.cpp
    ../mod-openvino/demix/mel_band_roformer.h
    ../mod-openvino/audio_sr/audio_sr.cpp
    ../mod-openvino/audio_sr/audio_sr.h
    ../mod-openvino/audio_sr/audiosr_common.h
    ../mod-openvino/audio_sr/autoencoder.cpp
    ../mod-openvino/audio_sr/autoencoder.h
    ../mod-openvino/audio_sr/ddim_sampler.cpp
    ../mod-openvino/audio_sr/ddim_sampler.h
    ../mod-openvino/audio_sr/ddpm_latent_diffusion.cpp
    ../mod-openvino/audio_sr/ddpm_latent_diffusion.h
    ../mod-openvino/audio_sr/distributions.h
)

target_compile_features(openvino PRIVATE cxx_std_17)
target_compile_options(openvino PRIVATE ${TORCH_CXX_FLAGS})
target_include_directories(openvino PRIVATE ../mod-openvino)
target_link_libraries(openvino PRIVATE openvino::runtime openvino::genai ${TORCH_LIBRARIES})
set_target_properties(openvino PROPERTIES PREFIX "")

if(APPLE)
    set_target_properties(openvino PROPERTIES SUFFIX ".dylib")
endif()
