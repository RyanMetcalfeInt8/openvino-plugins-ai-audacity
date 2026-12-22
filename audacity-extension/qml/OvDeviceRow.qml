// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// The framed "OpenVINO Inference Device" row.

import QtQuick
import QtQuick.Layouts

OvSection {
    id: section

    property string paramId: "device"

    RowLayout {
        Layout.fillWidth: true
        spacing: 12

        OvLabel { text: "OpenVINO Inference Device:" }
        OvCombo {
            paramId: section.paramId
            implicitWidth: 150
        }
        Item { Layout.fillWidth: true }
    }
}
