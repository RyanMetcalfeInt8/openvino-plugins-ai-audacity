const common = require("./common.js")

function createEffect() {
    const library = common.openLibrary()
    const modelChoices = common.models(library, "super-resolution")
    const deviceChoices = common.devices(library)
    if (!modelChoices.length)
        throw new Error("No Super Resolution models are installed")
    if (!deviceChoices.length)
        throw new Error("No OpenVINO inference devices are available")
    let activeJob = null
    let completedTracks = 0
    let trackCount = 0
    let cancelled = false

    return {
        parameters() {
            return [
                { id: "model", name: "Model", type: "enum", defaultValue: modelChoices[0].token, choices: modelChoices },
                { id: "encoder", name: "Encoder Device", type: "enum", defaultValue: deviceChoices[0].token, choices: deviceChoices },
                { id: "diffusion", name: "Diffusion Device", type: "enum", defaultValue: deviceChoices[0].token, choices: deviceChoices },
                { id: "decoder", name: "Decoder Device", type: "enum", defaultValue: deviceChoices[0].token, choices: deviceChoices },
                {
                    id: "chunkSize",
                    name: "Chunk Size",
                    type: "enum",
                    defaultValue: "10",
                    choices: [{ token: "10", name: "10.24 seconds" }, { token: "5", name: "5.12 seconds" }]
                },
                { id: "steps", name: "Steps", type: "int64", defaultValue: 50, min: 1, max: 100, step: 1 },
                { id: "guidance", name: "Guidance Scale", type: "double", defaultValue: 3.5, min: 1, max: 10, step: 0.1 },
                { id: "seed", name: "Seed", type: "int64", defaultValue: 42, min: 0, max: 2147483647, step: 1 },
                { id: "normalizeRms", name: "Normalize Output RMS", type: "bool", defaultValue: true }
            ]
        },

        validate(values) {
            if (!modelChoices.some(model => model.token === values.model))
                return "The selected model is not installed"
            if (![values.encoder, values.diffusion, values.decoder].every(
                value => deviceChoices.some(device => device.token === value)))
                return "A selected OpenVINO device is not available"
            const steps = Number(values.steps)
            const seed = Number(values.seed)
            if (!Number.isInteger(steps) || steps < 1 || steps > 100)
                return "Steps must be an integer between 1 and 100"
            if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647)
                return "Seed must be an integer between 0 and 2147483647"
            if (!Number.isFinite(values.guidance) || values.guidance < 1 || values.guidance > 10)
                return "Guidance Scale must be between 1 and 10"
            return ""
        },

        process(values, editSession, task) {
            const edit = common.project.beginEdit("Apply OpenVINO Super Resolution", editSession)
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
                    track.channelCount, 48000)
                try {
                    activeJob = library.dispatch("super-resolution.create", [
                        input, common.modelFolder(), values.model,
                        values.encoder, values.diffusion, values.decoder,
                        common.cacheFolder(), common.cacheEnabled(), values.chunkSize === "5",
                        Number(values.steps), values.guidance, Number(values.seed), values.normalizeRms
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
                                    name: `${track.name} - Super Resolution`,
                                    start: selection.start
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
            if (!task.report(progress, "Applying Super Resolution")) {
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

exports.createSuperResolution = createEffect
