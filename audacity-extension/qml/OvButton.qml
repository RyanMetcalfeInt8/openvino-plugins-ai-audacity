// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

import QtQuick

Rectangle {
    id: button

    readonly property var theme: api.theme
    property alias text: caption.text
    signal clicked

    implicitWidth: caption.implicitWidth + 28
    implicitHeight: 28
    radius: 4
    color: mouse.containsMouse ? Qt.lighter(theme.buttonColor, 1.15) : theme.buttonColor

    Text {
        id: caption
        anchors.centerIn: parent
        color: button.theme.fontPrimaryColor
        font: button.theme.bodyFont
    }
    MouseArea {
        id: mouse
        anchors.fill: parent
        hoverEnabled: true
        onClicked: button.clicked()
    }
}
