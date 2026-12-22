// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Custom dialog for the Text-to-Speech effect. See OvViewer.qml for how a viewer talks to the effect.

import QtQuick
import QtQuick.Layouts

OvViewer {
    id: root

    // "Manual text" is the first Text Source; the text box only applies to it.
    readonly property bool manualText: param("textSource") ? param("textSource").value === 0 : true

    OvModelManagerButton {}

    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 14
        rowSpacing: 10

        OvLabel { text: "TTS Model:" }
        OvCombo {
            Layout.fillWidth: true
            paramId: "model"
        }

        OvLabel { text: "Voice:" }
        OvCombo {
            Layout.fillWidth: true
            paramId: "voice"
        }

        OvLabel { text: "Language:" }
        OvCombo {
            Layout.fillWidth: true
            paramId: "language"
        }

        OvLabel { text: "Text Source:" }
        OvCombo {
            Layout.fillWidth: true
            paramId: "textSource"
        }
    }

    OvDeviceRow {
        Layout.fillWidth: true
    }

    OvLabel { text: "Text:"; opacity: root.manualText ? 1 : 0.4 }
    OvTextArea {
        Layout.fillWidth: true
        implicitHeight: 110
        paramId: "text"
        areaEnabled: root.manualText
    }
    OvLabel {
        visible: !root.manualText
        Layout.fillWidth: true
        secondary: true
        wrapMode: Text.WordWrap
        text: "The text of the selected labels will be spoken."
    }
}
