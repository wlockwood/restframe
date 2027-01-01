--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
RestframeTask.lua — Menu command: create a PanoGIF from the selection
------------------------------------------------------------------------------]]

local RestframeRun = require 'RestframeRun'

RestframeRun.fromSelection("Restframe PanoGIF", { panogif = "_panogif", panorama = "_panorama" }, {})
