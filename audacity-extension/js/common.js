const native = require("MuseApi.Native")
const preferences = require("Audacity.Preferences")
const project = require("Audacity.Project")

function openLibrary() {
    const library = native.open("openvino_ai_effects")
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

function models(library, effect) {
    const folder = modelFolder()
    const count = library.dispatch("models.count", [effect, folder])
    const result = []
    for (let index = 0; index < count; ++index) {
        result.push({
            token: library.dispatch("models.token", [effect, folder, index]),
            name: library.dispatch("models.name", [effect, folder, index])
        })
    }
    return result
}

function cacheFolder() {
    return preferences.value("cacheRoot", "")
}

function cacheEnabled() {
    return preferences.value("enableCache", true)
}

function readAudio(library, track, start, end, channelCount, sampleRate) {
    const audio = library.dispatch("audio.create", [channelCount, sampleRate])
    try {
        const reader = track.openReader({ start, end, channelCount, sampleRate })
        for (let chunk; (chunk = reader.read()) !== null;) {
            try {
                library.dispatch("audio.append", [audio].concat(chunk.channels))
            } finally {
                chunk.release()
            }
        }
        return audio
    } catch (error) {
        library.dispatch("object.destroy", [audio])
        throw error
    }
}

function writeAudio(library, edit, audio, route) {
    const channelCount = library.dispatch("audio.channelCount", [audio])
    const sampleRate = library.dispatch("audio.sampleRate", [audio])
    const sampleCount = library.dispatch("audio.sampleCount", [audio])
    const writer = edit.createAudioWriter({ channelCount, sampleRate })
    const blockSize = 65536
    let offset = 0

    if (sampleCount >= blockSize) {
        const chunk = writer.createChunk(blockSize)
        while (sampleCount - offset >= blockSize) {
            const copied = library.dispatch("audio.read", [audio, offset].concat(chunk.channels))
            if (copied !== blockSize || !writer.write(chunk))
                throw new Error("Could not write processed audio")
            offset += blockSize
        }
    }

    if (offset < sampleCount) {
        const count = sampleCount - offset
        const chunk = writer.createChunk(count)
        const copied = library.dispatch("audio.read", [audio, offset].concat(chunk.channels))
        if (copied !== count || !writer.write(chunk))
            throw new Error("Could not write processed audio")
    }

    if (route.track) {
        if (!writer.replace(route.track, route.start, route.end))
            throw new Error("Could not replace selected audio")
    } else if (!writer.addTrack(route.name, route.start)) {
        throw new Error("Could not add processed audio")
    }
}

function destroy(library, object) {
    if (object)
        library.dispatch("object.destroy", [object])
}

exports.openLibrary = openLibrary
exports.devices = devices
exports.modelFolder = modelFolder
exports.models = models
exports.cacheFolder = cacheFolder
exports.cacheEnabled = cacheEnabled
exports.readAudio = readAudio
exports.writeAudio = writeAudio
exports.destroy = destroy
exports.project = project
