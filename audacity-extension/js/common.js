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

// ---------------------------------------------------------------------------------------------------------------
// The effects' settings are defined once, in the native library (see native/effects.h). Here they are turned into
// the parameters of a dialog and handed back by name when an effect is started. Nothing in the JavaScript knows the
// names, defaults, ranges or the order of a native call's arguments.

// The native description of an effect: its settings with types, defaults, ranges and choices.
function effectDefinition(library, id) {
    const description = JSON.parse(library.dispatch("effects.describe", [modelFolder()]))
    const definition = description.effects.find(effect => effect.id === id)
    if (!definition)
        throw new Error(`The native library has no effect '${id}'`)
    return definition
}

// The dialog's parameters. The models and devices that are available, and the voices, depend on the machine, so they
// are asked from the library. `options.adjust[settingId](parameter, setting)` may change a parameter (and returns it,
// or a replacement); `options.voice` must supply { defaultValue, choices } for a "voice" setting.
function parameters(library, definition, options) {
    options = options || {}
    const adjust = options.adjust || {}
    const modelChoices = models(library, definition.id)
    const deviceChoices = devices(library)
    if (!modelChoices.length)
        throw new Error(`No ${definition.title} models are installed`)
    if (!deviceChoices.length)
        throw new Error("No OpenVINO inference devices are available")

    const result = []
    for (const setting of definition.settings) {
        if (!setting.ui)
            continue
        // A setting this build of the native library can't do is left out; a viewer greys out its control (hasParam).
        // Its default stays in effect, and the library rejects an explicit value.
        if (setting.available === false)
            continue
        const parameter = { id: setting.id, name: setting.name }
        if (setting.unit)
            parameter.unit = setting.unit
        switch (setting.type) {
        case "model":
            Object.assign(parameter, { type: "enum", defaultValue: modelChoices[0].token, choices: modelChoices })
            break
        case "device":
            Object.assign(parameter, { type: "enum", defaultValue: deviceChoices[0].token, choices: deviceChoices })
            break
        case "voice":
            Object.assign(parameter, { type: "enum" }, options.voice)
            break
        case "choice":
            Object.assign(parameter, { type: "enum", defaultValue: setting.default, choices: setting.choices })
            break
        case "bool":
            Object.assign(parameter, { type: "bool", defaultValue: setting.default })
            break
        case "int":
            Object.assign(parameter, { type: "int64", defaultValue: setting.default })
            break
        case "number":
            Object.assign(parameter, { type: "double", defaultValue: setting.default })
            break
        default:
            Object.assign(parameter, { type: "string", defaultValue: setting.default })
        }
        if (setting.min !== undefined)
            Object.assign(parameter, { min: setting.min, max: setting.max, step: setting.step })
        result.push(adjust[setting.id] ? adjust[setting.id](parameter, setting) : parameter)
    }
    return result
}

// A value of the dialog as the native library takes it.
function nativeValue(setting, value) {
    switch (setting.type) {
    case "bool": return !!value
    case "int":
    case "number": return Number(value)   // int64 parameters arrive as BigInt
    default: return String(value)
    }
}

// name, value, name, value ... for the settings of `definition` that `values` has, followed by `extra` (more pairs,
// such as ["input", audio]).
function settingArguments(definition, values, extra) {
    const result = []
    for (const setting of definition.settings) {
        if (!setting.repeatable && values[setting.id] !== undefined)
            result.push(setting.id, nativeValue(setting, values[setting.id]))
    }
    return result.concat(extra || [])
}

// "" if the values are fine, otherwise what is wrong.
function validate(library, definition, values, extra) {
    return library.dispatch("effects.validate",
        [definition.id, modelFolder()].concat(settingArguments(definition, values, extra)))
}

// A job for the effect. `extra`: more pairs, such as ["input", audio].
function startEffect(library, definition, values, extra) {
    return library.dispatch("effects.start", [definition.id, modelFolder(),
        "cacheFolder", cacheFolder(), "cacheEnabled", cacheEnabled()]
        .concat(settingArguments(definition, values, extra)))
}

// The sample rate an audio effect needs its input in (it depends on the model for some).
function inputRate(library, definition, model) {
    return library.dispatch("effects.inputRate", [definition.id, model])
}

exports.effectDefinition = effectDefinition
exports.parameters = parameters
exports.validate = validate
exports.startEffect = startEffect
exports.inputRate = inputRate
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
