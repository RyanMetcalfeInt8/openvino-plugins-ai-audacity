const common = require("./common.js")

const languageChoices = [
    ["auto", "Automatic"], ["<|en|>", "English"], ["<|af|>", "Afrikaans"], ["<|sq|>", "Albanian"],
    ["<|am|>", "Amharic"], ["<|ar|>", "Arabic"], ["<|hy|>", "Armenian"], ["<|as|>", "Assamese"],
    ["<|az|>", "Azerbaijani"], ["<|ba|>", "Bashkir"], ["<|eu|>", "Basque"], ["<|be|>", "Belarusian"],
    ["<|bn|>", "Bengali"], ["<|bs|>", "Bosnian"], ["<|br|>", "Breton"], ["<|bg|>", "Bulgarian"],
    ["<|ca|>", "Catalan"], ["<|zh|>", "Chinese"], ["<|hr|>", "Croatian"], ["<|cs|>", "Czech"],
    ["<|da|>", "Danish"], ["<|nl|>", "Dutch"], ["<|et|>", "Estonian"], ["<|fo|>", "Faroese"],
    ["<|fi|>", "Finnish"], ["<|fr|>", "French"], ["<|gl|>", "Galician"], ["<|ka|>", "Georgian"],
    ["<|de|>", "German"], ["<|el|>", "Greek"], ["<|gu|>", "Gujarati"], ["<|ht|>", "Haitian Creole"],
    ["<|ha|>", "Hausa"], ["<|haw|>", "Hawaiian"], ["<|he|>", "Hebrew"], ["<|hi|>", "Hindi"],
    ["<|hu|>", "Hungarian"], ["<|is|>", "Icelandic"], ["<|id|>", "Indonesian"], ["<|it|>", "Italian"],
    ["<|ja|>", "Japanese"], ["<|jw|>", "Javanese"], ["<|kn|>", "Kannada"], ["<|kk|>", "Kazakh"],
    ["<|km|>", "Khmer"], ["<|ko|>", "Korean"], ["<|lo|>", "Lao"], ["<|la|>", "Latin"],
    ["<|lv|>", "Latvian"], ["<|ln|>", "Lingala"], ["<|lt|>", "Lithuanian"], ["<|lb|>", "Luxembourgish"],
    ["<|mk|>", "Macedonian"], ["<|mg|>", "Malagasy"], ["<|ms|>", "Malay"], ["<|ml|>", "Malayalam"],
    ["<|mt|>", "Maltese"], ["<|mi|>", "Maori"], ["<|mr|>", "Marathi"], ["<|mn|>", "Mongolian"],
    ["<|my|>", "Myanmar"], ["<|ne|>", "Nepali"], ["<|no|>", "Norwegian"], ["<|nn|>", "Nynorsk"],
    ["<|oc|>", "Occitan"], ["<|ps|>", "Pashto"], ["<|fa|>", "Persian"], ["<|pl|>", "Polish"],
    ["<|pt|>", "Portuguese"], ["<|pa|>", "Punjabi"], ["<|ro|>", "Romanian"], ["<|ru|>", "Russian"],
    ["<|sa|>", "Sanskrit"], ["<|sr|>", "Serbian"], ["<|sn|>", "Shona"], ["<|sd|>", "Sindhi"],
    ["<|si|>", "Sinhala"], ["<|sk|>", "Slovak"], ["<|sl|>", "Slovenian"], ["<|so|>", "Somali"],
    ["<|es|>", "Spanish"], ["<|su|>", "Sundanese"], ["<|sw|>", "Swahili"], ["<|sv|>", "Swedish"],
    ["<|tl|>", "Tagalog"], ["<|tg|>", "Tajik"], ["<|ta|>", "Tamil"], ["<|tt|>", "Tatar"],
    ["<|te|>", "Telugu"], ["<|th|>", "Thai"], ["<|bo|>", "Tibetan"], ["<|tr|>", "Turkish"],
    ["<|tk|>", "Turkmen"], ["<|uk|>", "Ukrainian"], ["<|ur|>", "Urdu"], ["<|uz|>", "Uzbek"],
    ["<|vi|>", "Vietnamese"], ["<|cy|>", "Welsh"], ["<|yi|>", "Yiddish"], ["<|yo|>", "Yoruba"]
].map(([token, name]) => ({ token, name }))

function createEffect() {
    const library = common.openLibrary()
    const modelChoices = common.models(library, "speech-to-text")
    const deviceChoices = common.devices(library)
    // VAD is optional: it's only offered if a voice activity detection model is installed.
    const vadAvailable = common.models(library, "voice-activity-detection").length > 0
    if (!modelChoices.length)
        throw new Error("No Speech-to-Text models are installed")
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
                { id: "device", name: "Device", type: "enum", defaultValue: deviceChoices[0].token, choices: deviceChoices },
                {
                    id: "mode", name: "Mode", type: "enum", defaultValue: "transcribe",
                    choices: [{ token: "transcribe", name: "Transcribe" }, { token: "translate", name: "Translate" }]
                },
                { id: "language", name: "Source Language", type: "enum", defaultValue: "auto", choices: languageChoices },
                { id: "initialPrompt", name: "Initial Prompt", type: "string", defaultValue: "" },
                { id: "hotwords", name: "Hotwords", type: "string", defaultValue: "" },
                {
                    id: "useVad", name: vadAvailable ? "Use Voice Activity Detection" : "Use Voice Activity Detection (no VAD model installed)",
                    type: "bool", defaultValue: vadAvailable
                },
                { id: "vadEndSilence", name: "VAD End Silence", unit: "ms", type: "int64", defaultValue: 800, min: 100, max: 5000, step: 100 },
                { id: "vadMaxSegment", name: "VAD Max Segment", unit: "ms", type: "int64", defaultValue: 20000, min: 1000, max: 30000, step: 1000 },
                { id: "vadThreshold", name: "VAD Speech/Noise Threshold", type: "double", defaultValue: 0.6, min: 0, max: 1, step: 0.05 }
            ]
        },

        validate(values) {
            if (!modelChoices.some(model => model.token === values.model))
                return "The selected model is not installed"
            if (!deviceChoices.some(device => device.token === values.device))
                return "The selected OpenVINO device is not available"
            if (values.mode !== "transcribe" && values.mode !== "translate")
                return "The selected mode is invalid"
            if (!languageChoices.some(language => language.token === values.language))
                return "The selected language is invalid"
            if (values.useVad) {
                if (!vadAvailable)
                    return "Voice Activity Detection is enabled, but no VAD model is installed"
                const endSilence = Number(values.vadEndSilence)
                const maxSegment = Number(values.vadMaxSegment)
                if (!(endSilence >= 100 && endSilence <= 5000))
                    return "VAD End Silence must be between 100 and 5000 ms"
                if (!(maxSegment >= 1000 && maxSegment <= 30000))
                    return "VAD Max Segment must be between 1000 and 30000 ms"
                if (!(values.vadThreshold >= 0 && values.vadThreshold <= 1))
                    return "VAD Speech/Noise Threshold must be between 0 and 1"
            }
            return ""
        },

        process(values, editSession, task) {
            const edit = common.project.beginEdit("Run OpenVINO Speech-to-Text", editSession)
            const selection = edit.selection
            const tracks = selection.audioTracks
            const labelTrack = edit.createLabelTrack(`Speech-to-Text (${values.model})`)
            trackCount = tracks.length
            completedTracks = 0
            cancelled = false

            return tracks.reduce((promise, track) => promise.then(previous => {
                if (!previous || cancelled)
                    return false
                const input = common.readAudio(library, track, selection.start, selection.end, 1, 16000)
                try {
                    activeJob = library.dispatch("speechToText.create", [
                        input, common.modelFolder(), values.model, values.device,
                        common.cacheFolder(), common.cacheEnabled(), values.mode,
                        values.language, values.initialPrompt, values.hotwords,
                        !!values.useVad, Number(values.vadEndSilence), Number(values.vadMaxSegment), Number(values.vadThreshold)
                    ])
                } finally {
                    common.destroy(library, input)
                }

                return library.dispatchWorker("job.run", [activeJob]).then(
                    () => {
                        try {
                            if (cancelled)
                                return false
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
