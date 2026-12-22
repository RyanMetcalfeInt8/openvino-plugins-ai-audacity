const common = require("./common.js")

function createEffect() {
    const library = common.openLibrary()
    const definition = common.effectDefinition(library, "noise-suppression")
    const parameters = common.parameters(library, definition)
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
            const edit = common.project.beginEdit("Apply OpenVINO Noise Suppression", editSession)
            const selection = edit.selection
            const tracks = selection.audioTracks
            trackCount = tracks.length
            completedTracks = 0
            cancelled = false

            return tracks.reduce((promise, track) => promise.then(previous => {
                if (!previous || cancelled)
                    return false
                const input = common.readAudio(
                    library, track, selection.start, selection.end,
                    track.channelCount, common.inputRate(library, definition, values.model))
                try {
                    activeJob = common.startEffect(library, definition, values, ["input", input])
                } finally {
                    common.destroy(library, input)
                }

                return library.dispatchWorker("job.run", [activeJob]).then(
                    () => {
                        try {
                            if (cancelled || library.dispatch("job.outputCount", [activeJob]) !== 1)
                                return false
                            const output = library.dispatch("job.output", [activeJob, 0])
                            try {
                                common.writeAudio(library, edit, output, {
                                    track,
                                    start: selection.start,
                                    end: selection.end
                                })
                            } finally {
                                common.destroy(library, output)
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
                if (!result || cancelled) {
                    if (activeJob) {
                        common.destroy(library, activeJob)
                        activeJob = null
                    }
                    return false
                }
                edit.commit()
                return true
            })
        },

        poll(task) {
            if (!activeJob)
                return
            const current = library.dispatch("job.progress", [activeJob])
            const progress = trackCount ? (completedTracks + current) / trackCount : 1
            if (!task.report(progress, "Applying Noise Suppression")) {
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

exports.createNoiseSuppression = createEffect
