// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

import QtQuick

Text {
    readonly property var theme: api.theme
    property bool secondary: false

    color: secondary ? theme.fontSecondaryColor : theme.fontPrimaryColor
    font: theme.bodyFont
    verticalAlignment: Text.AlignVCenter
}
