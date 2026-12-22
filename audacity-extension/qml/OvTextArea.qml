// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// A multi-line text field bound to a string parameter (`paramId`).

import QtQuick

OvControl {
    id: area

    property string value: p ? p.text : ""
    property bool areaEnabled: true

    implicitHeight: 120
    implicitWidth: 300
    opacity: areaEnabled ? 1 : 0.4

    Rectangle {
        anchors.fill: parent
        radius: 4
        color: area.theme.textFieldColor
        border.color: edit.activeFocus ? area.theme.accentColor : area.theme.strokeColor
        border.width: 1
        clip: true

        Flickable {
            id: scroll
            anchors.fill: parent
            anchors.margins: 8
            contentWidth: width
            contentHeight: edit.implicitHeight
            boundsBehavior: Flickable.StopAtBounds
            clip: true

            TextEdit {
                id: edit
                width: scroll.width
                height: Math.max(implicitHeight, scroll.height)
                enabled: area.areaEnabled
                wrapMode: TextEdit.Wrap
                color: area.theme.fontPrimaryColor
                font: area.theme.bodyFont
                selectByMouse: true
                onTextChanged: {
                    if (activeFocus && area.paramId !== "" && area.viewer)
                        area.viewer.setText(area.paramId, text)
                }
            }
        }
    }

    Binding { target: edit; property: "text"; value: area.value; when: !edit.activeFocus }
}
