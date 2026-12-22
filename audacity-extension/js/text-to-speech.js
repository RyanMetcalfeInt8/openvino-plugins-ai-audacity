const common = require("./common.js")

function voiceChoices(library, model) {
    const folder = common.modelFolder()
    const count = library.dispatch("tts.voiceCount", [folder, model])
    const result = []
    for (let index = 0; index < count; ++index) {
        result.push({
            token: library.dispatch("tts.voiceToken", [folder, model, index]),
            name: library.dispatch("tts.voiceName", [folder, model, index])
        })
    }
    return result
}

function selectedLabelBlocks(selection) {
    const labels = []
    for (const track of selection.labelTracks) {
        for (const label of track.labels) {
            if (label.text)
                labels.push({ start: label.start, end: label.end, text: label.text })
        }
    }
    labels.sort((left, right) => left.start - right.start || left.end - right.end)

    const result = []
    for (const label of labels) {
        const previous = result[result.length - 1]
        if (previous && Math.abs(previous.end - label.start) <= 0.000001) {
            previous.end = Math.max(previous.end, label.end)
            previous.text += label.text
        } else {
            result.push(label)
        }
    }
    return result
}

// Like the AU3 plugin: "Selected labels" is only offered while a label track is selected.
function hasSelectedLabelTracks() {
    try {
        const selection = common.project.selection
        return !!selection && selection.labelTracks.length > 0
    } catch (error) {
        return false
    }
}

function createEffect() {
    const library = common.openLibrary()
    const definition = common.effectDefinition(library, "text-to-speech")
    const modelChoices = common.models(library, "text-to-speech")
    const allVoices = []
    const seenVoices = new Set()
    for (const model of modelChoices) {
        for (const choice of voiceChoices(library, model.token)) {
            if (!seenVoices.has(choice.token)) {
                seenVoices.add(choice.token)
                allVoices.push(choice)
            }
        }
    }
    if (!modelChoices.length)
        throw new Error("No Text-to-Speech models are installed")
    if (!allVoices.length)
        throw new Error("No Text-to-Speech voices are installed")
    let activeJob = null
    let cancelled = false

    return {
        parameters() {
            const preferredVoice = allVoices.some(voice => voice.token === "af_heart") ? "af_heart" : allVoices[0].token
            // Decided when the dialog opens, from the current selection. Labels selected: offer them, and
            // make them the default (as AU3 did).
            const labelsAvailable = hasSelectedLabelTracks()
            const textSources = [{ token: "manual", name: "Manual text" }]
            if (labelsAvailable)
                textSources.push({ token: "labels", name: "Selected labels" })
            const result = common.parameters(library, definition, {
                voice: { defaultValue: preferredVoice, choices: allVoices }
            })
            // Where the text comes from is the host's business (the selection), so it is not a native setting.
            result.splice(result.findIndex(parameter => parameter.id === "text"), 0, {
                id: "textSource", name: "Text Source", type: "enum", restore: false,
                defaultValue: labelsAvailable ? "labels" : "manual", choices: textSources
            })
            return result
        },

        validate(values) {
            if (values.textSource === "manual" && !values.text.trim())
                return "Enter text to generate speech"
            if (values.textSource !== "manual" && values.textSource !== "labels")
                return "The selected text source is invalid"
            return common.validate(library, definition, values)
        },

        process(values, editSession, task) {
            let step = "begin"
            const describe = error => new Error(`Text-to-Speech failed at '${step}': ${error && error.message ? error.message : error} ${error && error.stack ? error.stack : ""}`)
            try {
                return runProcess(values, editSession, task, s => { step = s }).catch(error => { throw describe(error) })
            } catch (error) {
                throw describe(error)
            }
        },

        poll(task) {
            if (!activeJob)
                return
            const progress = library.dispatch("job.progress", [activeJob])
            if (!task.report(progress, "Generating Text-to-Speech")) {
                cancelled = true
                library.dispatch("job.cancel", [activeJob])
            }
        },

        destroy() {
            if (activeJob)
                library.dispatch("job.cancel", [activeJob])
        }
    }

    function runProcess(values, editSession, task, mark) {
            mark("beginEdit")
            const edit = common.project.beginEdit("Generate OpenVINO Text-to-Speech", editSession)
            mark("selection")
            const selection = edit.selection
            mark("blocks")
            const blocks = values.textSource === "labels"
                ? selectedLabelBlocks(selection)
                : [{ start: selection.start, end: selection.end, text: values.text }]
            if (!blocks.length)
                throw new Error("No selected labels contain text")
            const baseStart = blocks[0].start
            mark("tracks")
            const tracks = selection.audioTracks
            const channelCount = tracks.length ? tracks[0].channelCount : 1
            mark("arguments")
            // The text goes in blocks: each starts at its time, relative to the first.
            const extra = ["channels", channelCount]
            for (const block of blocks)
                extra.push("textStart", block.start - baseStart, "text", block.text)

            mark("effects.start")
            activeJob = common.startEffect(library, definition, values, extra)
            cancelled = false
            mark("job.run")
            return library.dispatchWorker("job.run", [activeJob]).then(
                () => {
                    try {
                        mark("output")
                        if (cancelled || library.dispatch("job.outputCount", [activeJob]) !== 1)
                            return false
                        const output = library.dispatch("job.output", [activeJob, 0])
                        try {
                            mark("writeAudio")
                            common.writeAudio(library, edit, output, {
                                name: "Text-to-Speech",
                                start: baseStart
                            })
                        } finally {
                            common.destroy(library, output)
                        }
                        edit.commit()
                        return true
                    } finally {
                        common.destroy(library, activeJob)
                        activeJob = null
                    }
                },
                error => {
                    common.destroy(library, activeJob)
                    activeJob = null
                    throw error
                })
    }
}

exports.createTextToSpeech = createEffect
