// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// A framed group of controls, laid out in a column.

import QtQuick
import QtQuick.Layouts

Rectangle {
    readonly property var theme: api.theme
    default property alias content: inner.data

    implicitHeight: inner.implicitHeight + 20
    color: theme.backgroundSecondaryColor
    border.color: theme.strokeColor
    border.width: 1
    radius: 4

    ColumnLayout {
        id: inner
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8
    }
}
