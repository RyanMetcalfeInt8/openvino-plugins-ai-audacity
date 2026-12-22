// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// A single-line text field. With `paramId` it reads and writes a parameter; `kind` says how:
//   "string"  text          "int"  whole number (an int64 parameter)          "number"  decimal (a double parameter)
// The value is written while the user types, so it is never lost if Apply is pressed straight away. A value that
// the effect refuses (out of range, half typed) is simply not stored, and the box shows the stored value again when
// it loses focus.

import QtQuick

OvControl {
    id: field

    property string kind: "string"
    property string value: p ? (kind === "number" ? String(p.value) : p.text) : ""
    property bool fieldEnabled: true
    signal committed(string text)

    implicitHeight: 28
    implicitWidth: 120
    opacity: fieldEnabled ? 1 : 0.4

    function commit(text) {
        if (paramId !== "" && viewer) {
            if (kind === "number")
                viewer.setNumber(paramId, parseFloat(text))
            else
                viewer.setText(paramId, text)
        }
        committed(text)
    }

    Rectangle {
        anchors.fill: parent
        radius: 4
        color: field.theme.textFieldColor
        border.color: input.activeFocus ? field.theme.accentColor : field.theme.strokeColor
        border.width: 1

        TextInput {
            id: input
            anchors.fill: parent
            anchors.leftMargin: 8
            anchors.rightMargin: 8
            verticalAlignment: TextInput.AlignVCenter
            clip: true
            enabled: field.fieldEnabled
            color: field.theme.fontPrimaryColor
            font: field.theme.bodyFont
            selectByMouse: true
            validator: field.kind === "int" ? intValidator : field.kind === "number" ? numberValidator : null
            onTextEdited: field.commit(text)
        }
    }

    // Values arriving from the model (presets, reset) refresh the box unless the user is typing in it.
    Binding { target: input; property: "text"; value: field.value; when: !input.activeFocus }
    IntValidator { id: intValidator; bottom: 0; top: 1000000000 }
    DoubleValidator { id: numberValidator; bottom: 0; top: 1000000; decimals: 4; notation: DoubleValidator.StandardNotation }
}
