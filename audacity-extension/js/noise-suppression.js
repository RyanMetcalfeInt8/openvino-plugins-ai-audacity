const common = require("./common.js")

function createEffect() {
    const library = common.openLibrary()
    const modelChoices = common.models(library, "noise-suppression")
    const deviceChoices = common.devices(library)
    if (!modelChoices.length)
        throw new Error("No Noise Suppression models are installed")
    if (!deviceChoices.length)
        throw new Error("No OpenVINO inference devices are available")
    let activeJob = null
    let completedTracks = 0
    let trackCount = 0
    let cancelled = false

    return {
        parameters() {
            return [
                {
                    id: "model",
                    name: "Model",
                    type: "enum",
                    defaultValue: modelChoices[0].token,
                    choices: modelChoices
                },
                {
                    id: "device",
                    name: "Device",
                    type: "enum",
                    defaultValue: deviceChoices[0].token,
                    choices: deviceChoices
                },
                {
                    id: "attenuation",
                    name: "Attenuation Limit",
                    unit: "dB",
                    type: "double",
                    defaultValue: 100,
                    min: 0,
                    max: 100,
                    step: 1
                },
                {
                    id: "postFilter",
                    name: "Run DeepFilterNet3 post-filter",
                    type: "bool",
                    defaultValue: false
                }
            ]
        },

        validate(values) {
            if (!modelChoices.some(model => model.token === values.model))
                return "The selected model is not installed"
            if (!deviceChoices.some(device => device.token === values.device))
                return "The selected OpenVINO device is not available"
            if (!Number.isFinite(values.attenuation) || values.attenuation < 0 || values.attenuation > 100)
                return "Attenuation must be between 0 and 100 dB"
            if (values.postFilter && values.model !== "noise_suppression_deepfilternet3")
                return "The post-filter is available only with DeepFilterNet3"
            return ""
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
                const sampleRate = library.dispatch("noise.sampleRate", [values.model])
                const input = common.readAudio(
                    library, track, selection.start, selection.end,
                    track.channelCount, sampleRate)
                try {
                    activeJob = library.dispatch("noise.create", [
                        input,
                        common.modelFolder(),
                        values.model,
                        values.device,
                        common.cacheFolder(),
                        common.cacheEnabled(),
                        values.attenuation,
                        values.postFilter
                    ])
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
