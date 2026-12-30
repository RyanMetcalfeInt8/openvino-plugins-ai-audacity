# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: GPL-3.0-only

find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenVINOGenAI REQUIRED)

add_library(openvino MODULE
    native/audio.cpp
    native/audio.h
    native/demix_job.cpp
    native/demix_job.h
    native/effects.cpp
    native/effects.h
    native/dispatch.cpp
    native/dispatch.h
    native/extension_api.h
    native/job.cpp
    native/job.h
    native/model_catalog.cpp
    native/model_catalog.h
    native/model_cards.cpp
    native/model_cards.h
    native/model_manager.cpp
    native/model_manager.h
    ../mod-openvino/model_manager/http_client.cpp
    ../mod-openvino/model_manager/http_client.h
    ../mod-openvino/model_manager/model_downloader.cpp
    ../mod-openvino/model_manager/model_downloader.h
    ../mod-openvino/model_manager/model_store.cpp
    ../mod-openvino/model_manager/model_store.h
    ../mod-openvino/model_manager/path_utils.h
    ../mod-openvino/model_manager/sha256.cpp
    ../mod-openvino/model_manager/sha256.h
    native/native_object.h
    native/noise_suppression.cpp
    native/noise_suppression.h
    native/super_resolution.cpp
    native/super_resolution.h
    native/text_to_speech.cpp
    native/text_to_speech.h
    native/speech_to_text.cpp
    native/speech_to_text.h
    ../mod-openvino/noise_suppression/denseunet.cpp
    ../mod-openvino/noise_suppression/denseunet.h
    ../mod-openvino/noise_suppression/deepfilternet/deepfilter.cpp
    ../mod-openvino/noise_suppression/deepfilternet/deepfilter.h
    ../mod-openvino/noise_suppression/deepfilternet/dfnet_model.cpp
    ../mod-openvino/noise_suppression/deepfilternet/dfnet_model.h
    ../mod-openvino/dsp/fft.h
    ../mod-openvino/dsp/iir.h
    ../mod-openvino/dsp/stft.h
    ../mod-openvino/demix/demix.cpp
    ../mod-openvino/demix/demix.h
    ../mod-openvino/demix/demix_models.cpp
    ../mod-openvino/demix/demix_models.h
    ../mod-openvino/demix/apollo.cpp
    ../mod-openvino/demix/apollo.h
    ../mod-openvino/demix/htdemucs.cpp
    ../mod-openvino/demix/htdemucs.h
    ../mod-openvino/demix/mdx23c.cpp
    ../mod-openvino/demix/mdx23c.h
    ../mod-openvino/demix/mel_band_roformer.cpp
    ../mod-openvino/demix/mel_band_roformer.h
    ../mod-openvino/speech_to_text/asr_runner.cpp
    ../mod-openvino/speech_to_text/asr_runner.h
    ../mod-openvino/text_to_speech/tts.cpp
    ../mod-openvino/text_to_speech/tts.h
    ../mod-openvino/audio_sr/audio_sr.cpp
    ../mod-openvino/audio_sr/audio_sr.h
    ../mod-openvino/audio_sr/audiosr_common.h
    ../mod-openvino/audio_sr/audiosr_runner.cpp
    ../mod-openvino/audio_sr/audiosr_runner.h
    ../mod-openvino/audio_sr/autoencoder.cpp
    ../mod-openvino/audio_sr/autoencoder.h
    ../mod-openvino/audio_sr/ddim_sampler.cpp
    ../mod-openvino/audio_sr/ddim_sampler.h
    ../mod-openvino/audio_sr/ddpm_latent_diffusion.cpp
    ../mod-openvino/audio_sr/ddpm_latent_diffusion.h
)

# HTTP backend. WinHTTP on Windows; a libcurl backend (http_curl.cpp) can be added for Linux and macOS behind
# the same HttpClient interface (see mod-openvino/model_manager/http_client.h and http_client.cpp).
if(WIN32)
    target_sources(openvino PRIVATE ../mod-openvino/model_manager/http_winhttp.cpp)
    target_link_libraries(openvino PRIVATE winhttp)
endif()

# Voice Activity Detection for Speech-to-Text uses an experimental OpenVINO GenAI API (ov::genai::VAD) that is not in the
# released or nightly GenAI builds yet. Off by default: the VAD code isn't compiled and the dialog greys out the VAD check
# box. Turn it on with a GenAI build that has openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp.
option(OPENVINO_GENAI_ENABLE_VAD "Build Voice Activity Detection support (needs an OpenVINO GenAI with the VAD API)" OFF)
if(OPENVINO_GENAI_ENABLE_VAD)
    target_compile_definitions(openvino PRIVATE OPENVINO_GENAI_ENABLE_VAD=1)
endif()

target_compile_features(openvino PRIVATE cxx_std_17)
target_include_directories(openvino PRIVATE ../mod-openvino)
target_link_libraries(openvino PRIVATE openvino::runtime openvino::genai)
set_target_properties(openvino PROPERTIES
    PREFIX ""
    OUTPUT_NAME "openvino_ai_effects")

if(APPLE)
    set(_extension_platform macos)
    set_target_properties(openvino PROPERTIES SUFFIX ".dylib" INSTALL_RPATH "@loader_path")
elseif(WIN32)
    set(_extension_platform windows)
else()
    set(_extension_platform linux)
    set_target_properties(openvino PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _architecture_count)
    if(_architecture_count GREATER 1)
        set(_extension_architecture universal)
    else()
        set(_extension_architecture "${CMAKE_OSX_ARCHITECTURES}")
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(_extension_architecture arm64)
else()
    set(_extension_architecture x86_64)
endif()

set(_extension_native_dir "platform/${_extension_platform}/${_extension_architecture}")
get_filename_component(_openvino_runtime_root "${OpenVINO_DIR}/.." ABSOLUTE)
if(WIN32)
    set(_tbb_runtime_dir "${_openvino_runtime_root}/3rdparty/tbb/bin")
else()
    set(_tbb_runtime_dir "${_openvino_runtime_root}/3rdparty/tbb/lib")
endif()
set(_dependency_dirs
    "$<TARGET_FILE_DIR:openvino::runtime>"
    "${_tbb_runtime_dir}")
set(_system_runtime_excludes
    "^/System/Library/"
    "^/usr/lib/"
    "^/lib/")
if(WIN32)
    list(APPEND _system_runtime_excludes
        ".*[/\\\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\\\].*\\.dll")
endif()

install(FILES manifest.json DESTINATION .)
install(DIRECTORY js DESTINATION .)
install(DIRECTORY qml DESTINATION .)
install(TARGETS openvino
    RUNTIME_DEPENDENCIES
        PRE_EXCLUDE_REGEXES "api-ms-" "ext-ms-" "libomp" "libtbb"
        POST_EXCLUDE_REGEXES ${_system_runtime_excludes}
        DIRECTORIES ${_dependency_dirs}
    LIBRARY DESTINATION "${_extension_native_dir}"
    RUNTIME DESTINATION "${_extension_native_dir}"
    FRAMEWORK DESTINATION "${_extension_native_dir}")
install(DIRECTORY "$<TARGET_FILE_DIR:openvino::runtime>/"
    DESTINATION "${_extension_native_dir}"
    FILES_MATCHING
        PATTERN "pkgconfig" EXCLUDE
        PATTERN "*openvino*plugin*"
        PATTERN "*openvino_tokenizers*"
        PATTERN "*openvino_ir_frontend*")
install(DIRECTORY "${_tbb_runtime_dir}/"
    DESTINATION "${_extension_native_dir}"
    FILES_MATCHING
        PATTERN "cmake" EXCLUDE
        PATTERN "pkgconfig" EXCLUDE
        PATTERN "*tbb*.dll"
        PATTERN "*tbb*.dylib"
        PATTERN "*tbb*.so*")

set(_extension_package "${CMAKE_BINARY_DIR}/openvino-ai-effects-${PROJECT_VERSION}.mext")
add_custom_target(package_mext
    COMMAND "${CMAKE_COMMAND}"
        -DBUILD_DIR=${CMAKE_BINARY_DIR}
        -DSTAGE_DIR=${CMAKE_BINARY_DIR}/mext
        -DOUTPUT_FILE=${_extension_package}
        -DCONFIG=$<CONFIG>
        -P "${CMAKE_CURRENT_LIST_DIR}/cmake/package.cmake"
    DEPENDS openvino
    VERBATIM)

# ov_bench: runs the effects from the command line (no Audacity needed). It only loads the native library at run time,
# so it has no OpenVINO dependency of its own. Not part of the extension package.
add_executable(ov_bench tools/ov_bench/ov_bench.cpp)
target_compile_features(ov_bench PRIVATE cxx_std_17)
target_include_directories(ov_bench PRIVATE native)
target_link_libraries(ov_bench PRIVATE ${CMAKE_DL_LIBS})
find_package(Threads REQUIRED)
target_link_libraries(ov_bench PRIVATE Threads::Threads)
if(WIN32)
    target_link_libraries(ov_bench PRIVATE psapi)
endif()
