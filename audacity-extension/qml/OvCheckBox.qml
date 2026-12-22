// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// A check box. With `paramId` it reads and writes a boolean parameter; without, it is local: bind `checked` and
// react to `toggled`.

import QtQuick

OvControl {
    id: box

    property alias text: caption.text
    property bool checked: p ? p.value : false
    property bool boxEnabled: true
    signal toggled(bool on)

    implicitHeight: 24
    implicitWidth: 24 + caption.implicitWidth
    opacity: boxEnabled ? 1 : 0.4

    Rectangle {
        id: frame
        width: 18
        height: 18
        anchors.verticalCenter: parent.verticalCenter
        radius: 3
        color: box.checked ? box.theme.accentColor : box.theme.textFieldColor
        border.color: box.theme.strokeColor
        border.width: 1
        Text {
            anchors.centerIn: parent
            visible: box.checked
            text: "✓"
            color: box.theme.fontPrimaryColor
            font.bold: true
        }
    }
    OvLabel {
        id: caption
        anchors.left: frame.right
        anchors.leftMargin: 6
        anchors.verticalCenter: parent.verticalCenter
    }
    MouseArea {
        anchors.fill: parent
        enabled: box.boxEnabled
        onClicked: {
            const on = !box.checked
            if (box.paramId !== "" && box.viewer)
                box.viewer.setChecked(box.paramId, on)
            box.toggled(on)
        }
    }
}
