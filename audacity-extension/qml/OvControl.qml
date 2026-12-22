// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Base of the controls that can be bound to an effect parameter. Finds the enclosing OvViewer.

import QtQuick

Item {
    id: control

    readonly property var theme: api.theme

    // The parameter (by id) this control reads and writes. Leave empty for a purely local control.
    property string paramId: ""

    property var viewer: null
    readonly property var p: viewer && paramId !== "" ? viewer.param(paramId) : null

    Component.onCompleted: {
        let ancestor = parent
        while (ancestor && !ancestor.isOvViewer)
            ancestor = ancestor.parent
        viewer = ancestor
    }
}
