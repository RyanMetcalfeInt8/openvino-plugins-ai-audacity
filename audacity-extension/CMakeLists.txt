# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: GPL-3.0-only

find_package(OpenVINO REQUIRED COMPONENTS Runtime)

add_library(openvino MODULE
    native/dispatch.cpp
    native/dispatch.h
    native/extension_api.h
)

target_compile_features(openvino PRIVATE cxx_std_17)
target_link_libraries(openvino PRIVATE openvino::runtime)
set_target_properties(openvino PROPERTIES PREFIX "")

if(APPLE)
    set_target_properties(openvino PROPERTIES SUFFIX ".dylib")
endif()
