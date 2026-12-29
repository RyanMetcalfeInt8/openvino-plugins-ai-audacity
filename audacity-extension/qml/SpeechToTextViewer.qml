// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Custom dialog for the Speech-to-Text effect. See OvViewer.qml for how a viewer talks to the effect.

import QtQuick
import QtQuick.Layouts

OvViewer {
    id: root

    property bool showAdvanced: false
    readonly property bool vadOn: param("useVad") ? param("useVad").value : false

    OvModelManagerButton {}

    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 14
        rowSpacing: 10

        OvLabel { text: "Model:" }
        OvCombo {
            Layout.fillWidth: true
            paramId: "model"
        }

        OvLabel { text: "Mode:" }
        RowLayout {
            spacing: 14
            OvCombo {
                paramId: "mode"
                implicitWidth: 170
            }
            OvLabel { text: "Source Language:" }
            OvCombo {
                paramId: "language"
                implicitWidth: 200
            }
        }
    }

    OvDeviceRow {
        Layout.fillWidth: true
    }

    // A build without VAD support doesn't offer the parameter (see OPENVINO_GENAI_ENABLE_VAD): the box stays off and greyed out.
    OvCheckBox {
        text: root.hasParam("useVad") ? "Use Voice Activity Detection"
                                      : "Use Voice Activity Detection (not available in this build)"
        paramId: "useVad"
        boxEnabled: root.hasParam("useVad")
        checked: root.vadOn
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

        OvLabel { text: "Initial prompt:" }
        OvTextBox {
            Layout.fillWidth: true
            paramId: "initialPrompt"
        }

        OvLabel { text: "Hotwords:" }
        OvTextBox {
            Layout.fillWidth: true
            paramId: "hotwords"
        }

        OvLabel { text: "VAD end silence (ms):"; opacity: root.vadOn ? 1 : 0.4 }
        OvTextBox {
            paramId: "vadEndSilence"
            kind: "int"
            fieldEnabled: root.vadOn
        }

        OvLabel { text: "VAD max segment (ms):"; opacity: root.vadOn ? 1 : 0.4 }
        OvTextBox {
            paramId: "vadMaxSegment"
            kind: "int"
            fieldEnabled: root.vadOn
        }

        OvLabel { text: "VAD speech/noise threshold:"; opacity: root.vadOn ? 1 : 0.4 }
        OvTextBox {
            paramId: "vadThreshold"
            kind: "number"
            fieldEnabled: root.vadOn
        }
    }
}
