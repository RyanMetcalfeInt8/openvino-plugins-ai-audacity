// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Custom dialog for the Super Resolution effect. See OvViewer.qml for how a viewer talks to the effect.

import QtQuick
import QtQuick.Layouts

OvViewer {
    id: root

    property bool showAdvanced: false

    OvModelManagerButton {}

    RowLayout {
        Layout.fillWidth: true
        spacing: 14
        OvLabel { text: "Model:" }
        OvCombo {
            Layout.fillWidth: true
            paramId: "model"
        }
    }

    // Super Resolution runs three networks; each can use a different device.
    OvSection {
        Layout.fillWidth: true

        GridLayout {
            Layout.fillWidth: true
            columns: 2
            columnSpacing: 14
            rowSpacing: 8

            OvLabel { text: "Encoder Device:" }
            OvCombo { paramId: "encoder"; implicitWidth: 170 }

            OvLabel { text: "DDPM Device:" }
            OvCombo { paramId: "diffusion"; implicitWidth: 170 }

            OvLabel { text: "Decoder Device:" }
            OvCombo { paramId: "decoder"; implicitWidth: 170 }
        }
    }

    OvCheckBox {
        text: "Normalize output RMS"
        paramId: "normalizeRms"
    }

    OvCheckBox {
        text: "Advanced options"
        checked: root.showAdvanced
        onToggled: on => root.showAdvanced = on
    }

    GridLayout {
        Layout.fillWidth: true
        visible: root.showAdvanced
        columns: 2
        columnSpacing: 14
        rowSpacing: 10

        OvLabel { text: "Chunk size:" }
        OvCombo { paramId: "chunkSize"; implicitWidth: 170 }

        OvLabel { text: "Seed:" }
        OvTextBox { paramId: "seed"; kind: "int" }

        OvLabel { text: "Steps:" }
        OvTextBox { paramId: "steps"; kind: "int" }

        OvLabel { text: "Guidance scale:" }
        OvTextBox { paramId: "guidance"; kind: "number" }
    }
}
