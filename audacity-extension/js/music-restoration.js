const demix = require("./demix.js")

function createEffect() {
    return demix.createEffect({
        effect: "music-restoration",
        title: "Music Restoration",
        progress: "Restoring Music"
    })
}

exports.createMusicRestoration = createEffect
