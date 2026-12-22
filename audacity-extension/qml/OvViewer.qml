// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Base of the custom effect dialogs of this extension.
//
// Provides what every viewer needs: the theme, the effect's parameters by id (from `effect.parameters`, the small
// API the host gives to an extension's dialog), helpers to write them (`effect.setValue`), and the click-away
// handling for the drop-down lists. A viewer is an OvViewer whose children are laid out in a column:
//
//     OvViewer {
//         OvLabel { text: "Hello" }
//         OvCombo { paramId: "model" }
//     }

import QtQuick
import QtQuick.Layouts

Rectangle {
    id: root

    readonly property bool isOvViewer: true
    readonly property var theme: api.theme

    default property alias content: column.data
    property int contentWidth: 640

    // The dialog can't be resized, and the drop-down lists need room, so don't be shorter than this.
    property int minimumHeight: 340

    property Item openCombo: null

    implicitWidth: contentWidth
    implicitHeight: Math.max(column.implicitHeight + 32, minimumHeight)
    width: implicitWidth
    height: implicitHeight
    color: theme.backgroundPrimaryColor

    // `effect` is what the host gives an extension's dialog (see ExtensionEffectViewApi in Audacity). Its
    // `parameters` is a list of maps: id, name, type ("bool" | "choice" | "number" | "integer" | "text" | "file"),
    // value, text, choices, min, max, step, readOnly, hidden.
    readonly property var registry: {
        const byId = {}
        const list = effect.parameters
        for (let i = 0; i < list.length; ++i)
            byId[list[i].id] = list[i]
        return byId
    }

    function param(id) {
        return registry[id]
    }

    function hasParam(id) {
        return registry[id] !== undefined
    }

    // choice: the index into the parameter's `choices`
    function setChoice(id, index) {
        effect.setValue(id, index)
    }

    function setChecked(id, on) {
        effect.setValue(id, on)
    }

    // strings and whole numbers
    function setText(id, text) {
        effect.setValue(id, text)
    }

    // decimal numbers
    function setNumber(id, number) {
        if (isFinite(number))
            effect.setValue(id, number)
    }

    function openModelManager() {
        extension.openAction("model-manager")
    }

    function closePopups() {
        if (openCombo)
            openCombo.close()
        openCombo = null
    }

    // Click anywhere outside an open drop-down to close it.
    MouseArea {
        anchors.fill: parent
        z: 900
        enabled: root.openCombo !== null
        onClicked: root.closePopups()
    }

    ColumnLayout {
        id: column
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12
    }
}
