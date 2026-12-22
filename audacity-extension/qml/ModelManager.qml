// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// OpenVINO Model Manager: lists every model the extension knows, and installs / removes them.
//
// Proof of concept: this QML form calls the extension's native library directly. That needs a host that gives forms
// `extension.require(...)` (see the "permissions" list in manifest.json).

import QtQuick
import QtQuick.Layouts

Rectangle {
    id: root

    width: 1180
    height: 640

    readonly property var theme: api.theme
    color: theme.backgroundPrimaryColor

    property var library: null
    property string modelRoot: ""
    property string fatalError: ""
    property string filter: "all"          // all | installed | missing
    property string message: ""
    property var jobs: ({})                // model id -> native install job
    property string confirmRemoveId: ""
    property string selectedId: ""          // model whose card is shown
    property string cardTitle: ""
    property string cardHtml: ""

    ListModel { id: rows }

    // ------------------------------------------------------------------------------------------------------------
    function formatBytes(bytes) {
        if (bytes >= 1073741824)
            return (bytes / 1073741824).toFixed(2) + " GB"
        if (bytes >= 1048576)
            return (bytes / 1048576).toFixed(1) + " MB"
        if (bytes >= 1024)
            return (bytes / 1024).toFixed(0) + " KB"
        return bytes + " B"
    }

    function init() {
        if (typeof extension === "undefined") {
            fatalError = "This version of Audacity does not let extension forms use native libraries."
            return
        }
        const native = extension.require("MuseApi.Native")
        const preferences = extension.require("Audacity.Preferences")
        if (!native || !preferences) {
            fatalError = "The extension is not allowed to use the native library from a form (see \"permissions\" in manifest.json)."
            return
        }
        library = native.open("openvino_ai_effects")
        if (!library) {
            fatalError = "The OpenVINO native library could not be loaded."
            return
        }
        modelRoot = preferences.value("modelRoot", "")
        refresh()
    }

    function refresh() {
        if (!library)
            return
        const data = JSON.parse(library.dispatch("catalog.list", [modelRoot]))
        rows.clear()
        for (const model of data.models) {
            const active = jobs[model.id] !== undefined
            rows.append({
                modelId: model.id,
                name: model.name,
                effectName: model.effectName,
                state: model.state,
                files: model.files,
                missingFiles: model.missingFiles,
                bytes: model.bytes,
                missingBytes: model.missingBytes,
                downloadable: model.downloadable,
                busy: active,
                progress: 0,
                detail: ""
            })
        }
        applyFilter()
    }

    function applyFilter() {
        // The list view hides rows through its delegate's visibility; nothing to rebuild.
        listView.forceLayout()
    }

    function rowIndex(id) {
        for (let i = 0; i < rows.count; ++i)
            if (rows.get(i).modelId === id)
                return i
        return -1
    }

    function showCard(id, name) {
        if (!library)
            return
        if (selectedId === id) {                // second click on the same model closes the card
            selectedId = ""
            return
        }
        let html = ""
        try {
            html = library.dispatch("catalog.card", [id])
        } catch (error) {
            html = ""
        }
        cardTitle = name
        cardHtml = html !== "" ? html : "<p>There is no model card for this model.</p>"
        selectedId = id
    }

    function openLink(link) {
        // Only web links; the card text comes from our own manifest, but keep it that way.
        if (link.indexOf("https://") === 0 || link.indexOf("http://") === 0)
            api.interactive.openUrl(link)
    }

    function install(id) {
        if (jobs[id] !== undefined)
            return
        message = ""
        let job
        try {
            job = library.dispatch("catalog.installJob", [modelRoot, id])
        } catch (error) {
            message = "Could not start the install: " + error
            return
        }
        jobs[id] = job
        const index = rowIndex(id)
        rows.setProperty(index, "busy", true)
        pollTimer.start()
        library.dispatchWorker("job.run", [job]).then(
            () => finishJob(id, ""),
            error => finishJob(id, String(error)))
    }

    function finishJob(id, errorText) {
        const job = jobs[id]
        if (job !== undefined) {
            library.dispatch("object.destroy", [job])
            delete jobs[id]
        }
        if (errorText)
            message = "Installing failed: " + errorText.replace(/^Error: /, "")
        if (Object.keys(jobs).length === 0)
            pollTimer.stop()
        refresh()
    }

    function cancel(id) {
        if (jobs[id] !== undefined)
            library.dispatch("job.cancel", [jobs[id]])
    }

    function removeModel(id) {
        confirmRemoveId = ""
        message = ""
        try {
            library.dispatch("catalog.remove", [modelRoot, id])
        } catch (error) {
            message = "Could not remove the model: " + error
        }
        refresh()
    }

    function pollJobs() {
        for (const id of Object.keys(jobs)) {
            const index = rowIndex(id)
            if (index < 0)
                continue
            let state
            try {
                state = JSON.parse(library.dispatch("catalog.installState", [jobs[id]]))
            } catch (error) {
                continue
            }
            const total = Math.max(state.bytesTotal, state.bytesDone)
            rows.setProperty(index, "progress", total > 0 ? state.bytesDone / total : 0)
            rows.setProperty(index, "detail",
                             state.fileCount > 0
                             ? formatBytes(state.bytesDone) + " of " + formatBytes(total)
                               + "  -  file " + state.fileIndex + " of " + state.fileCount + "  -  " + state.file
                             : "Starting...")
        }
    }

    Timer {
        id: pollTimer
        interval: 250
        repeat: true
        onTriggered: root.pollJobs()
    }

    Component.onCompleted: init()

    // ------------------------------------------------------------------------------------------------------------
    component FlatButton: Rectangle {
        id: button
        property alias text: label.text
        property bool primary: false
        property bool danger: false
        signal clicked

        implicitWidth: Math.max(88, label.implicitWidth + 28)
        implicitHeight: 30
        radius: 4
        opacity: enabled ? 1 : 0.4
        color: {
            if (primary)
                return mouse.pressed ? Qt.darker(root.theme.accentColor, 1.2) : root.theme.accentColor
            if (danger)
                return mouse.containsMouse ? "#8a3030" : "#6b2626"
            return mouse.containsMouse ? Qt.lighter(root.theme.buttonColor, 1.15) : root.theme.buttonColor
        }

        Text {
            id: label
            anchors.centerIn: parent
            color: root.theme.fontPrimaryColor
            font: root.theme.bodyFont
        }

        MouseArea {
            id: mouse
            anchors.fill: parent
            hoverEnabled: true
            onClicked: button.clicked()
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12

        Text {
            text: "OpenVINO Model Manager"
            color: root.theme.fontPrimaryColor
            font: root.theme.titleBoldFont
        }

        Text {
            Layout.fillWidth: true
            visible: root.fatalError === ""
            text: "Model folder: " + (root.modelRoot === "" ? "(not set - choose one in the extension's preferences)" : root.modelRoot)
            color: root.theme.fontSecondaryColor
            font: root.theme.bodyFont
            elide: Text.ElideMiddle
        }

        Text {
            Layout.fillWidth: true
            Layout.fillHeight: true
            visible: root.fatalError !== ""
            text: root.fatalError
            color: root.theme.fontPrimaryColor
            font: root.theme.largeBodyFont
            wrapMode: Text.WordWrap
        }

        RowLayout {
            visible: root.fatalError === ""
            spacing: 8

            Repeater {
                model: [
                    { key: "all", title: "All" },
                    { key: "installed", title: "Installed" },
                    { key: "missing", title: "Not installed" }
                ]
                delegate: FlatButton {
                    required property var modelData
                    text: modelData.title
                    primary: root.filter === modelData.key
                    onClicked: { root.filter = modelData.key; root.applyFilter() }
                }
            }
            Item { Layout.fillWidth: true }
            FlatButton { text: "Refresh"; onClicked: root.refresh() }
        }

        RowLayout {
          Layout.fillWidth: true
          Layout.fillHeight: true
          visible: root.fatalError === ""
          spacing: 12

          Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: root.theme.backgroundSecondaryColor
            border.color: root.theme.strokeColor
            border.width: 1
            radius: 4
            clip: true

            ListView {
                id: listView
                anchors.fill: parent
                anchors.margins: 1
                model: rows
                boundsBehavior: Flickable.StopAtBounds
                spacing: 0

                section.property: "effectName"
                section.criteria: ViewSection.FullString
                section.delegate: Rectangle {
                    width: listView.width
                    height: 30
                    color: root.theme.backgroundTertiaryColor
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.left: parent.left
                        anchors.leftMargin: 12
                        text: section
                        color: root.theme.fontPrimaryColor
                        font: root.theme.bodyBoldFont
                    }
                }

                delegate: Item {
                    id: rowItem
                    required property int index
                    required property string modelId
                    required property string name
                    required property string state
                    required property int files
                    required property int missingFiles
                    required property double bytes
                    required property double missingBytes
                    required property bool downloadable
                    required property bool busy
                    required property double progress
                    required property string detail

                    readonly property bool shown: root.filter === "all"
                                                  || (root.filter === "installed" && (state === "installed" || state === "update"))
                                                  || (root.filter === "missing" && state !== "installed" && state !== "update")

                    width: listView.width
                    height: shown ? (busy ? 74 : 48) : 0
                    visible: shown

                    Rectangle {
                        anchors.bottom: parent.bottom
                        width: parent.width
                        height: 1
                        color: root.theme.strokeColor
                        opacity: 0.5
                    }

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 12
                        anchors.rightMargin: 12
                        spacing: 12

                        ColumnLayout {
                            Layout.fillWidth: true
                            Layout.alignment: Qt.AlignVCenter
                            spacing: 2

                            Text {
                                Layout.fillWidth: true
                                text: rowItem.name
                                color: root.theme.fontPrimaryColor
                                font: root.theme.bodyFont
                                elide: Text.ElideRight
                            }
                            Text {
                                Layout.fillWidth: true
                                visible: !rowItem.busy
                                text: rowItem.state === "installed"
                                      ? root.formatBytes(rowItem.bytes)
                                      : rowItem.state === "update"
                                        ? root.formatBytes(rowItem.bytes) + " - these files are not of the version this release expects"
                                      : rowItem.state === "partial"
                                        ? rowItem.missingFiles + " of " + rowItem.files + " files missing - "
                                          + root.formatBytes(rowItem.missingBytes) + " to download"
                                        : root.formatBytes(rowItem.bytes) + " download"
                                          + (rowItem.downloadable ? "" : " (no download source yet - install manually)")
                                color: root.theme.fontSecondaryColor
                                font: root.theme.bodyFont
                                elide: Text.ElideRight
                            }

                            // Progress while installing
                            Rectangle {
                                Layout.fillWidth: true
                                visible: rowItem.busy
                                height: 8
                                radius: 4
                                color: root.theme.backgroundTertiaryColor
                                Rectangle {
                                    width: parent.width * rowItem.progress
                                    height: parent.height
                                    radius: 4
                                    color: root.theme.accentColor
                                }
                            }
                            Text {
                                Layout.fillWidth: true
                                visible: rowItem.busy
                                text: rowItem.detail
                                color: root.theme.fontSecondaryColor
                                font: root.theme.bodyFont
                                elide: Text.ElideMiddle
                            }
                        }

                        Text {
                            visible: !rowItem.busy
                            text: rowItem.state === "installed" ? "Installed" : rowItem.state === "update" ? "Update available"
                                  : rowItem.state === "partial" ? "Incomplete" : "Not installed"
                            color: rowItem.state === "installed" ? "#5fbf6a"
                                   : rowItem.state === "partial" || rowItem.state === "update" ? "#e0b050" : root.theme.fontSecondaryColor
                            font: root.theme.bodyBoldFont
                            Layout.preferredWidth: 120
                            horizontalAlignment: Text.AlignRight
                        }

                        FlatButton {
                            text: "Info"
                            primary: root.selectedId === rowItem.modelId
                            onClicked: root.showCard(rowItem.modelId, rowItem.name)
                        }
                        FlatButton {
                            visible: rowItem.busy
                            text: "Cancel"
                            onClicked: root.cancel(rowItem.modelId)
                        }
                        FlatButton {
                            visible: !rowItem.busy && rowItem.state !== "installed"
                            enabled: rowItem.downloadable
                            primary: true
                            text: rowItem.state === "partial" ? "Resume" : rowItem.state === "update" ? "Update" : "Install"
                            onClicked: root.install(rowItem.modelId)
                        }
                        FlatButton {
                            visible: !rowItem.busy && rowItem.state !== "missing" && root.confirmRemoveId !== rowItem.modelId
                            text: "Remove"
                            onClicked: root.confirmRemoveId = rowItem.modelId
                        }
                        FlatButton {
                            visible: !rowItem.busy && root.confirmRemoveId === rowItem.modelId
                            danger: true
                            text: "Confirm remove"
                            onClicked: root.removeModel(rowItem.modelId)
                        }
                    }
                }
            }
          }

          // Model card
          Rectangle {
            Layout.preferredWidth: 400
            Layout.fillHeight: true
            visible: root.selectedId !== ""
            color: root.theme.backgroundSecondaryColor
            border.color: root.theme.strokeColor
            border.width: 1
            radius: 4
            clip: true

            Flickable {
                id: cardScroll
                anchors.fill: parent
                anchors.margins: 12
                contentWidth: width
                contentHeight: cardText.implicitHeight
                boundsBehavior: Flickable.StopAtBounds

                Text {
                    id: cardText
                    width: cardScroll.width
                    text: root.cardHtml
                    textFormat: Text.RichText
                    wrapMode: Text.WordWrap
                    color: root.theme.fontPrimaryColor
                    linkColor: root.theme.linkColor
                    font: root.theme.bodyFont
                    onLinkActivated: link => root.openLink(link)
                }
            }
          }
        }

        Text {
            Layout.fillWidth: true
            visible: root.message !== ""
            text: root.message
            color: "#e08080"
            font: root.theme.bodyFont
            wrapMode: Text.WordWrap
        }
    }
}
