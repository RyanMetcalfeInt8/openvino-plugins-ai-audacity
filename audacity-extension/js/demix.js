const common = require("./common.js")

function createEffect(config) {
    const library = common.openLibrary()
    const modelChoices = common.models(library, config.effect)
    const deviceChoices = common.devices(library)
    if (!modelChoices.length)
        throw new Error(`No ${config.title} models are installed`)
    if (!deviceChoices.length)
        throw new Error("No OpenVINO inference devices are available")
    let activeJob = null
    let completedTracks = 0
    let trackCount = 0
    let cancelled = false

    return {
        parameters() {
            const result = [{
                id: "model",
                name: "Model",
                type: "enum",
                defaultValue: modelChoices[0].token,
                choices: modelChoices
            }]
            if (config.modes) {
                result.push({
                    id: "mode",
                    name: "Separation Mode",
                    type: "enum",
                    defaultValue: config.modes[0].token,
                    choices: config.modes
                })
            }
            result.push(
                {
                    id: "device",
                    name: "Device",
                    type: "enum",
                    defaultValue: deviceChoices[0].token,
                    choices: deviceChoices
                },
                {
                    id: "overlaps",
                    name: "Overlaps",
                    type: "int64",
                    defaultValue: 2,
                    min: 1,
                    max: 8,
                    step: 1
                })
            return result
        },

        validate(values) {
            if (!modelChoices.some(model => model.token === values.model))
                return "The selected model is not installed"
            if (!deviceChoices.some(device => device.token === values.device))
                return "The selected OpenVINO device is not available"
            const overlaps = Number(values.overlaps)
            if (!Number.isInteger(overlaps) || overlaps < 1 || overlaps > 8)
                return "Overlaps must be an integer between 1 and 8"
            return config.validate ? config.validate(values) : ""
        },

        process(values, editSession, task) {
            const edit = common.project.beginEdit(`Apply OpenVINO ${config.title}`, editSession)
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
                    track.channelCount, 44100)
                try {
                    activeJob = library.dispatch("demix.create", [
                        input,
                        config.effect,
                        common.modelFolder(),
                        values.model,
                        values.device,
                        common.cacheFolder(),
                        common.cacheEnabled(),
                        Number(values.overlaps),
                        values.mode || "all"
                    ])
                } finally {
                    common.destroy(library, input)
                }

                return library.dispatchWorker("job.run", [activeJob]).then(
                    () => {
                        try {
                            if (cancelled)
                                return false
                            const count = library.dispatch("job.outputCount", [activeJob])
                            for (let index = 0; index < count; ++index) {
                                const output = library.dispatch("job.output", [activeJob, index])
                                try {
                                    const stem = library.dispatch("job.outputName", [activeJob, index])
                                    common.writeAudio(library, edit, output, {
                                        name: `${track.name} - ${stem}`,
                                        start: selection.start
                                    })
                                } finally {
                                    common.destroy(library, output)
                                }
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
            if (!task.report(progress, config.progress)) {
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

exports.createEffect = createEffect
