// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <string_view>

namespace openvino_audacity
{
// The model card (a small HTML document) for a manifest "info_key", or an empty view if there is none.
std::string_view modelCardHtml(std::string_view infoKey);
} // namespace openvino_audacity
