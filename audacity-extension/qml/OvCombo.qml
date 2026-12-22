// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// A drop-down list. With `paramId` it reads and writes an enumeration parameter. `activated` is emitted after the
// parameter was written, for additional reactions.
//
// The list can't extend past the dialog, which can't be resized, so it opens upward when there is more room above,
// is limited to the room available inside the viewer, and scrolls.

import QtQuick

OvControl {
    id: combo

    // A viewer may show other texts (`choices`) for some of the parameter's choices only; `indexMap[i]` is then the
    // parameter's choice index of the i-th entry shown.
    property var indexMap: null
    property var choices: p ? p.choices : []
    property int currentIndex: p ? (indexMap ? indexMap.indexOf(p.value) : p.value) : 0
    property bool comboEnabled: true
    signal activated(int index)

    implicitHeight: 28
    implicitWidth: 220
    z: popup.visible ? 1000 : 0
    opacity: comboEnabled ? 1 : 0.4

    readonly property int rowHeight: 28
    readonly property int margin: 6

    function close() {
        popup.visible = false
    }

    function choose(index) {
        if (viewer)
            viewer.closePopups()
        if (paramId !== "" && viewer)
            viewer.setChoice(paramId, indexMap ? indexMap[index] : index)
        activated(index)
    }

    // Decides where the list goes, using the space inside the viewer, then shows it.
    function openList() {
        const wanted = (choices ? choices.length : 0) * rowHeight + 2
        let below = 10000
        let above = 0
        let shift = 0
        const width = Math.max(combo.width, 260)
        if (viewer) {
            const topLeft = combo.mapToItem(viewer, 0, 0)
            below = viewer.height - (topLeft.y + combo.height) - margin
            above = topLeft.y - margin
            // keep the list inside the viewer horizontally as well
            shift = Math.min(0, viewer.width - margin - (topLeft.x + width))
        }
        const openUp = below < Math.min(wanted, 5 * rowHeight) && above > below
        const room = Math.max(openUp ? above : below, 2 * rowHeight)
        popup.width = width
        popup.height = Math.min(wanted, room)
        // The list lives in the viewer (see `parent` below), so position it in the viewer's coordinates.
        const origin = viewer ? combo.mapToItem(viewer, 0, 0) : Qt.point(0, 0)
        popup.x = origin.x + shift
        popup.y = origin.y + (openUp ? -popup.height - 2 : combo.height + 2)
        popup.visible = true
        list.positionViewAtIndex(Math.max(0, currentIndex), ListView.Contain)
        if (viewer)
            viewer.openCombo = combo
    }

    Rectangle {
        anchors.fill: parent
        radius: 4
        color: combo.theme.buttonColor

        Text {
            anchors.left: parent.left
            anchors.leftMargin: 10
            anchors.right: arrow.left
            anchors.rightMargin: 6
            anchors.verticalCenter: parent.verticalCenter
            text: combo.choices && combo.currentIndex >= 0 && combo.currentIndex < combo.choices.length
                  ? combo.choices[combo.currentIndex] : ""
            color: combo.theme.fontPrimaryColor
            font: combo.theme.bodyFont
            elide: Text.ElideRight
        }
        Text {
            id: arrow
            anchors.right: parent.right
            anchors.rightMargin: 8
            anchors.verticalCenter: parent.verticalCenter
            text: "▾"
            color: combo.theme.fontPrimaryColor
        }
        MouseArea {
            anchors.fill: parent
            enabled: combo.comboEnabled
            onClicked: {
                const wasOpen = popup.visible
                if (combo.viewer)
                    combo.viewer.closePopups()
                if (!wasOpen)
                    combo.openList()
            }
        }
    }

    Rectangle {
        id: popup
        visible: false
        // Attached to the viewer itself, not to the combo: a sibling that comes later in the layout (the device group,
        // for example) would otherwise paint over the list.
        parent: combo.viewer ? combo.viewer : combo
        z: 1000
        color: combo.theme.popupBackgroundColor
        border.color: combo.theme.strokeColor
        border.width: 1
        radius: 4
        clip: true

        ListView {
            id: list
            anchors.fill: parent
            anchors.margins: 1
            model: combo.choices
            boundsBehavior: Flickable.StopAtBounds
            delegate: Rectangle {
                width: list.width
                height: combo.rowHeight
                color: itemMouse.containsMouse ? combo.theme.buttonColor
                       : index === combo.currentIndex ? combo.theme.backgroundTertiaryColor : "transparent"
                Text {
                    anchors.left: parent.left
                    anchors.leftMargin: 10
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    text: modelData
                    color: combo.theme.fontPrimaryColor
                    font: combo.theme.bodyFont
                    elide: Text.ElideRight
                }
                MouseArea {
                    id: itemMouse
                    anchors.fill: parent
                    hoverEnabled: true
                    onClicked: combo.choose(index)
                }
            }
        }
    }
}
