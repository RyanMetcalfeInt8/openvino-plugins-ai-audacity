// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// "Open Model Manager" on its own line, left aligned (as at the top of the AU3 dialogs).

import QtQuick
import QtQuick.Layouts

OvControl {
    implicitWidth: button.implicitWidth
    implicitHeight: button.implicitHeight
    Layout.alignment: Qt.AlignLeft

    OvButton {
        id: button
        text: "Open Model Manager"
        onClicked: if (viewer) viewer.openModelManager()
    }
}
