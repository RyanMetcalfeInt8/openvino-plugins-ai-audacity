// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "extension_api.h"

namespace openvino_audacity
{
const ext_value &argument(const ext_value *args, uint32_t count, uint32_t index, uint32_t type);

std::string_view stringArgument(const ext_value *args, uint32_t count, uint32_t index);
double numberArgument(const ext_value *args, uint32_t count, uint32_t index);
bool boolArgument(const ext_value *args, uint32_t count, uint32_t index);
ext_buffer bufferArgument(const ext_value *args, uint32_t count, uint32_t index);

void returnNone(ext_value &result);
void returnBool(ext_value &result, bool value);
void returnNumber(ext_value &result, double value);
void returnString(ext_value &result, std::string value);
void returnObject(ext_value &result, void *value);

// The OpenVINO devices that can be used for inference.
const std::vector<std::string> &availableDeviceNames();

int32_t dispatch(std::string_view call, const ext_value *args, uint32_t count, ext_value &result);
} // namespace openvino_audacity
