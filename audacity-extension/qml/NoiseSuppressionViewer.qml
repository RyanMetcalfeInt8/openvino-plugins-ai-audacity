// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Custom dialog for the Noise Suppression effect. See OvViewer.qml for how a viewer talks to the effect.

import QtQuick
import QtQuick.Layouts

OvViewer {
    id: root

    property bool showAdvanced: false

    // The advanced options depend on the model family; the models' display names tell them apart.
    readonly property var modelParam: param("model")
    readonly property string modelName: modelParam && modelParam.value >= 0 && modelParam.value < modelParam.choices.length
                                        ? String(modelParam.choices[modelParam.value]) : ""
    readonly property bool isDeepFilter: modelName.indexOf("DeepFilterNet") >= 0
    readonly property bool isDeepFilter3: modelName.indexOf("DeepFilterNet3") >= 0

    OvModelManagerButton {}

    RowLayout {
        Layout.fillWidth: true
        spacing: 14
        OvLabel { text: "Noise Suppression Model:" }
        OvCombo {
            Layout.fillWidth: true
            paramId: "model"
            onActivated: index => {
                // The post-filter exists only for DeepFilterNet3; don't carry a stale "on" over to another model.
                const names = root.param("model") ? root.param("model").choices : []
                if (index >= 0 && index < names.length && String(names[index]).indexOf("DeepFilterNet3") < 0)
                    root.setChecked("postFilter", false)
            }
        }
    }

    OvDeviceRow {
        Layout.fillWidth: true
    }

    OvCheckBox {
        text: "Advanced options"
        checked: root.showAdvanced
        onToggled: on => root.showAdvanced = on
    }

    OvSection {
        Layout.fillWidth: true
        visible: root.showAdvanced && root.isDeepFilter

        OvLabel { text: "Attenuation limit (dB)"; font: root.theme.bodyBoldFont }
        OvLabel {
            Layout.fillWidth: true
            secondary: true
            wrapMode: Text.WordWrap
            text: "100 means no attenuation limit (full noise suppression).\nFor little noise reduction, set to 6 - 12. For medium, 18 - 24."
        }
        OvTextBox {
            paramId: "attenuation"
            kind: "number"
        }
    }

    OvCheckBox {
        visible: root.showAdvanced && root.isDeepFilter3
        paramId: "postFilter"
        text: "Enable post-filter that slightly over-attenuates very noisy sections"
    }

    OvLabel {
        visible: root.showAdvanced && !root.isDeepFilter
        secondary: true
        text: "No advanced options are available for this model."
    }
}
