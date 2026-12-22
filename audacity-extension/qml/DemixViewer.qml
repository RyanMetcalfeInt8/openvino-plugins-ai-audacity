// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Custom dialog shared by Music Separation, Music Restoration and Reverb Removal (they have the same parameters;
// the separation mode only exists for models that have modes). See OvViewer.qml.

import QtQuick
import QtQuick.Layouts

OvViewer {
    id: root

    // What the selected model can produce, from the native library: [{mode: "all" | "instrumental", label}, ...].
    // The "mode" parameter's choices are in the order all, instrumental. Without the library, its own texts are used.
    readonly property var modeTokens: ["all", "instrumental"]
    readonly property var nativeLibrary: {
        try {
            const native = extension.require("MuseApi.Native")
            return native ? native.open("openvino_ai_effects") : null
        } catch (error) {
            return null
        }
    }
    readonly property var modelParam: param("model")
    readonly property string modelName: modelParam && modelParam.value >= 0 && modelParam.value < modelParam.choices.length
                                        ? String(modelParam.choices[modelParam.value]) : ""
    readonly property var modes: {
        if (!nativeLibrary || modelName === "" || !hasParam("mode"))
            return []
        try {
            return JSON.parse(nativeLibrary.dispatch("demix.modes", [modelName]))
        } catch (error) {
            return []
        }
    }
    readonly property var modeLabels: modes.map(entry => entry.label)
    readonly property var modeIndexes: modes.map(entry => modeTokens.indexOf(entry.mode))

    // A mode the new model can't do (the crowd model has only one, for example) is replaced by the first it can.
    onModesChanged: {
        if (modeIndexes.length > 0 && modeIndexes.indexOf(param("mode").value) < 0)
            setChoice("mode", modeIndexes[0])
    }

    OvModelManagerButton {}

    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 14
        rowSpacing: 10

        OvLabel { text: "Model Selection:" }
        OvCombo {
            Layout.fillWidth: true
            paramId: "model"
        }

        OvLabel { text: "Separation Mode:"; visible: root.hasParam("mode") }
        OvCombo {
            Layout.fillWidth: true
            visible: root.hasParam("mode")
            paramId: "mode"
            choices: root.modes.length > 0 ? root.modeLabels : (p ? p.choices : [])
            indexMap: root.modes.length > 0 ? root.modeIndexes : null
        }
    }

    OvDeviceRow {
        Layout.fillWidth: true
    }

    RowLayout {
        spacing: 14
        OvLabel { text: "Overlaps (1 - 8):" }
        OvTextBox {
            paramId: "overlaps"
            kind: "int"
            implicitWidth: 90
        }
    }
}
