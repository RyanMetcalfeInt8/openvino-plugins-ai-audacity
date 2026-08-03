const demix = require("./demix.js")

function createEffect() {
    return demix.createEffect({
        effect: "reverb-removal",
        title: "Reverb Removal",
        progress: "Removing Reverb",
        modes: [
            { token: "all", name: "No Reverb" },
            { token: "instrumental", name: "No Reverb and Only Reverb" }
        ]
    })
}

exports.createReverbRemoval = createEffect
