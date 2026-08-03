// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string_view>

#include "extension_api.h"

namespace openvino_audacity
{
int32_t dispatchNoiseSuppression(std::string_view call, const ext_value *args, uint32_t count, ext_value &result);
}
