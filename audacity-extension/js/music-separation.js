const demix = require("./demix.js")

function createEffect() {
    return demix.createEffect({
        effect: "music-separation",
        title: "Music Separation",
        progress: "Separating Music",
        modes: [
            { token: "all", name: "All stems" },
            { token: "instrumental", name: "Target and instrumental" }
        ],
        validate(values) {
            if (values.model === "music_separation_mel_crowd_aufr33_viperx" && values.mode !== "instrumental")
                return "The crowd model produces Crowd and No Crowd tracks"
            if (values.model === "music_separation_msdx23c_drum_sep_jarredou" && values.mode !== "all")
                return "The drum model produces all drum stems"
            return ""
        }
    })
}

exports.createMusicSeparation = createEffect
