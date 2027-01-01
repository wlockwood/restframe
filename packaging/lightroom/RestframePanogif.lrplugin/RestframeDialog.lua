--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
RestframeDialog.lua — Native Lightroom Parameter Modal Dialog
------------------------------------------------------------------------------]]

local LrView = import 'LrView'
local LrDialogs = import 'LrDialogs'

local RestframeRun = require 'RestframeRun'

local RestframeDialog = {}

--- Present the configuration dialog to the user.
-- @param propertyTable Observable property table storing settings
-- @param isVideo Boolean indicating if the selected item is a video clip
-- @return "ok" if user clicked Create/Render, "cancel" otherwise
function RestframeDialog.show(propertyTable, isVideo)
    local f = LrView.osFactory()

    local rates = {
        { title = "24 fps (Cinematic)", value = 24 },
        { title = "30 fps (Standard)", value = 30 },
        { title = "60 fps (Smooth)", value = 60 },
        { title = "12 fps (Timelapse / Compact GIF)", value = 12 },
    }
    if isVideo then
        table.insert(rates, 1, { title = "Same as the video", value = 0 })
    end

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
                    items = LrView.bind 'format_items',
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
                    items = rates,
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
                    items = RestframeRun.MOTION_MODES,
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
                    title = "Stack generated output with the first selected photo",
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
