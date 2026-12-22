const demix = require("./demix.js")

function createEffect() {
    return demix.createEffect({
        effect: "reverb-removal",
        title: "Reverb Removal",
        progress: "Removing Reverb"
    })
}

exports.createReverbRemoval = createEffect
