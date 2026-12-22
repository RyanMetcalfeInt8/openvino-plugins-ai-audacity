const demix = require("./demix.js")

function createEffect() {
    return demix.createEffect({
        effect: "music-separation",
        title: "Music Separation",
        progress: "Separating Music"
    })
}

exports.createMusicSeparation = createEffect
