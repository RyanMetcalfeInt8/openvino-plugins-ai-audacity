const native = require("MuseApi.Native")
const preferences = require("Audacity.Preferences")
const project = require("Audacity.Project")

function openLibrary() {
    const library = native.open("openvino")
    if (!library)
        throw new Error("The OpenVINO native library could not be loaded")
    return library
}

function devices(library) {
    const count = library.dispatch("devices.count", [])
    const result = []
    for (let index = 0; index < count; ++index) {
        const name = library.dispatch("devices.name", [index])
        result.push({ token: name, name })
    }
    return result
}

function modelFolder() {
    return preferences.value("modelRoot", "")
}

function cacheFolder() {
    return preferences.value("cacheRoot", "")
}

function cacheEnabled() {
    return preferences.value("enableCache", true)
}

exports.openLibrary = openLibrary
exports.devices = devices
exports.modelFolder = modelFolder
exports.cacheFolder = cacheFolder
exports.cacheEnabled = cacheEnabled
exports.project = project
