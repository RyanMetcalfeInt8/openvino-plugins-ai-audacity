const common = require("./common.js")

function createEffect() {
    const library = common.openLibrary()
    const definition = common.effectDefinition(library, "speech-to-text")
    // VAD is optional: it's only offered if a voice activity detection model is installed. (In a build without VAD
    // support the library marks the VAD settings unavailable and common.parameters leaves them out.)
    const vadAvailable = common.models(library, "voice-activity-detection").length > 0
    const parameters = common.parameters(library, definition, {
        adjust: {
            useVad(parameter) {
                if (!vadAvailable)
                    parameter.name += " (no VAD model installed)"
                return parameter
            }
        }
    })
    let activeJob = null
    let completedTracks = 0
    let trackCount = 0
    let cancelled = false

    return {
        parameters() {
            return parameters
        },

        validate(values) {
            return common.validate(library, definition, values)
        },

        process(values, editSession, task) {
            const edit = common.project.beginEdit("Run OpenVINO Speech-to-Text", editSession)
            const selection = edit.selection
            const tracks = selection.audioTracks
            trackCount = tracks.length
            completedTracks = 0
            cancelled = false

            return tracks.reduce((promise, track) => promise.then(previous => {
                if (!previous || cancelled)
                    return false
                const input = common.readAudio(library, track, selection.start, selection.end,
                    definition.input.channels, common.inputRate(library, definition, values.model))
                try {
                    activeJob = common.startEffect(library, definition, values, ["input", input])
                } finally {
                    common.destroy(library, input)
                }

                return library.dispatchWorker("job.run", [activeJob]).then(
                    () => {
                        try {
                            if (cancelled)
                                return false
                            // Every audio track gets a label track of its own (named after it, if there are several).
                            const labelTrack = edit.createLabelTrack(tracks.length > 1 && track.name
                                ? `Speech-to-Text (${values.model}) - ${track.name}`
                                : `Speech-to-Text (${values.model})`)
                            const count = library.dispatch("job.textRangeCount", [activeJob])
                            for (let index = 0; index < count; ++index) {
                                const start = selection.start + library.dispatch("job.textRangeStart", [activeJob, index])
                                const end = selection.start + library.dispatch("job.textRangeEnd", [activeJob, index])
                                const text = library.dispatch("job.textRangeText", [activeJob, index])
                                if (!labelTrack.addLabel(start, end, text))
                                    throw new Error("Could not add a transcription label")
                            }
                            ++completedTracks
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
            }), Promise.resolve(true)).then(result => {
                if (!result || cancelled)
                    return false
                edit.commit()
                return true
            })
        },

        poll(task) {
            if (!activeJob)
                return
            const current = library.dispatch("job.progress", [activeJob])
            const progress = trackCount ? (completedTracks + current) / trackCount : 1
            if (!task.report(progress, "Running Speech-to-Text")) {
                cancelled = true
                library.dispatch("job.cancel", [activeJob])
            }
        },

        destroy() {
            if (activeJob)
                library.dispatch("job.cancel", [activeJob])
        }
    }
}

exports.createSpeechToText = createEffect
