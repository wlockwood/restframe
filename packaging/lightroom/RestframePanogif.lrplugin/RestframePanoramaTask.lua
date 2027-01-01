--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
RestframePanoramaTask.lua — Menu command: create a consensus panorama
------------------------------------------------------------------------------]]

local RestframeRun = require 'RestframeRun'

RestframeRun.fromSelection(
    "Restframe Consensus Panorama",
    { panogif = "_panogif", panorama = "_consensus_panorama" },
    { mode = "panorama", format = "tiff", show_live = false, bg_mode = "transparent" }
)
