--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
RestframeDialog.lua — Native Lightroom Parameter Modal Dialog
------------------------------------------------------------------------------]]

local LrView = import 'LrView'
local LrDialogs = import 'LrDialogs'
local LrBinding = import 'LrBinding'

local RestframeDialog = {}

--- Present the configuration dialog to the user.
-- @param propertyTable Observable property table storing settings
-- @param isVideo Boolean indicating if the selected item is a video clip
-- @return "ok" if user clicked Create/Render, "cancel" otherwise
function RestframeDialog.show(propertyTable, isVideo)
    local f = LrView.osFactory()

    local contents = f:column {
        bind_to_object = propertyTable,
        spacing = f:control_spacing(),

        -- Header Information
        f:static_text {
            title = isVideo
                and "Create a progressive PanoGIF or un-panned canvas from the selected video."
                or "Create a progressive PanoGIF animation or consensus panorama from the selected burst sequence.",
            font = "<system/bold>",
            fill_horizontal = 1,
        },

        f:separator { fill_horizontal = 1 },

        -- Section 1: Output Mode & Format
        f:group_box {
            title = "Output Settings",
            fill_horizontal = 1,
            spacing = f:control_spacing(),

            f:row {
                f:static_text {
                    title = "Mode:",
                    width = LrView.share 'label_width',
                    alignment = 'right',
                },
                f:popup_menu {
                    value = LrView.bind 'mode',
                    items = {
                        { title = "Progressive PanoGIF (Animated Canvas)", value = "panogif" },
                        { title = "Static Consensus Panorama (Single Image)", value = "panorama" },
                    },
                    fill_horizontal = 1,
                },
            },

            f:row {
                f:static_text {
                    title = "Format:",
                    width = LrView.share 'label_width',
                    alignment = 'right',
                },
                f:popup_menu {
                    value = LrView.bind 'format',
                    items = {
                        { title = "Animated GIF (.gif)", value = "gif" },
                        { title = "MP4 Video (H.264 / AAC Audio)", value = "mp4" },
                        { title = "MP4 Video (H.265 / HEVC)", value = "mp4-h265" },
                        { title = "QuickTime MOV (ProRes 422 HQ)", value = "mov-prores" },
                        { title = "TIFF Master (.tif)", value = "tiff" },
                        { title = "PNG Image (.png)", value = "png" },
                        { title = "JPEG Image (.jpg)", value = "jpeg" },
                    },
                    fill_horizontal = 1,
                },
            },

            f:row {
                f:static_text {
                    title = "Framerate (FPS):",
                    width = LrView.share 'label_width',
                    alignment = 'right',
                },
                f:popup_menu {
                    value = LrView.bind 'fps',
                    items = {
                        { title = "24.0 fps (Cinematic)", value = 24.0 },
                        { title = "30.0 fps (Standard)", value = 30.0 },
                        { title = "60.0 fps (Smooth)", value = 60.0 },
                        { title = "12.0 fps (Timelapse / Compact GIF)", value = 12.0 },
                    },
                    fill_horizontal = 1,
                },
            },
        },

        -- Section 2: Motion Alignment & Equalization
        f:group_box {
            title = "Alignment & Canvas Options",
            fill_horizontal = 1,
            spacing = f:control_spacing(),

            f:row {
                f:static_text {
                    title = "Motion Model:",
                    width = LrView.share 'label_width',
                    alignment = 'right',
                },
                f:popup_menu {
                    value = LrView.bind 'motion_mode',
                    items = {
                        { title = "Hybrid LK + Trajectory (Recommended)", value = "hybrid" },
                        { title = "Affine Lucas-Kanade", value = "affine" },
                        { title = "Translation Only", value = "translation" },
                    },
                    fill_horizontal = 1,
                },
            },

            f:row {
                f:static_text {
                    title = "Background Fill:",
                    width = LrView.share 'label_width',
                    alignment = 'right',
                },
                f:popup_menu {
                    value = LrView.bind 'bg_mode',
                    items = {
                        { title = "Black", value = "black" },
                        { title = "Dark Charcoal", value = "charcoal" },
                        { title = "Transparent", value = "transparent" },
                    },
                    fill_horizontal = 1,
                },
            },

            f:row {
                f:spacer { width = LrView.share 'label_width' },
                f:checkbox {
                    title = "Equalize photometric exposure across frames",
                    value = LrView.bind 'exposure_equalize',
                },
            },

            f:row {
                f:spacer { width = LrView.share 'label_width' },
                f:checkbox {
                    title = "Overlay active live frame drifting on progressive canvas",
                    value = LrView.bind 'show_live',
                },
            },
        },

        -- Section 3: Catalog & Stacking
        f:group_box {
            title = "Lightroom Catalog Integration",
            fill_horizontal = 1,
            spacing = f:control_spacing(),

            f:row {
                f:spacer { width = LrView.share 'label_width' },
                f:checkbox {
                    title = "Add generated output directly to Lightroom Catalog",
                    value = LrView.bind 'add_to_catalog',
                },
            },

            f:row {
                f:spacer { width = LrView.share 'label_width' },
                f:checkbox {
                    title = "Stack generated output with original selection",
                    value = LrView.bind 'stack_with_originals',
                },
            },

            f:row {
                f:spacer { width = LrView.share 'label_width' },
                f:checkbox {
                    title = "Tag with keywords ('Restframe', 'PanoGIF')",
                    value = LrView.bind 'add_keywords',
                },
            },
        },
    }

    local action = LrDialogs.presentModalDialog {
        title = "Restframe — PanoGIF & Panorama Generator",
        contents = contents,
        actionVerb = "Create",
        cancelVerb = "Cancel",
    }

    return action
end

return RestframeDialog
