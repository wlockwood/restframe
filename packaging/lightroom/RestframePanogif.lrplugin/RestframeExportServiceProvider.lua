--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
RestframeExportServiceProvider.lua — Export Dialog Integration
------------------------------------------------------------------------------]]

local LrView = import 'LrView'
local LrDialogs = import 'LrDialogs'
local LrFileUtils = import 'LrFileUtils'
local LrPathUtils = import 'LrPathUtils'

local RestframeInit = require 'RestframeInit'
local RestframeRun = require 'RestframeRun'

local exportServiceProvider = {}

exportServiceProvider.exportPresetFields = {
    { key = 'restframe_mode', default = "panogif" },
    { key = 'restframe_format', default = "gif" },
    { key = 'restframe_motion_mode', default = "hybrid" },
    { key = 'restframe_exposure_equalize', default = true },
    { key = 'restframe_show_live', default = true },
    { key = 'restframe_bg_mode', default = "black" },
    { key = 'restframe_fps', default = 24 },
}

function exportServiceProvider.startDialog(propertyTable)
    RestframeRun.followMode(propertyTable, 'restframe_')
end

function exportServiceProvider.sectionsForTopOfDialog(f, propertyTable)
    return {
        {
            title = "Restframe PanoGIF Options",
            f:column {
                spacing = f:control_spacing(),

                f:row {
                    f:static_text {
                        title = "Mode:",
                        width = LrView.share 'restframe_label',
                        alignment = 'right',
                    },
                    f:popup_menu {
                        value = LrView.bind 'restframe_mode',
                        items = {
                            { title = "Progressive PanoGIF Animation", value = "panogif" },
                            { title = "Static Consensus Panorama", value = "panorama" },
                        },
                        fill_horizontal = 1,
                    },
                },

                f:row {
                    f:static_text {
                        title = "Container Format:",
                        width = LrView.share 'restframe_label',
                        alignment = 'right',
                    },
                    f:popup_menu {
                        value = LrView.bind 'restframe_format',
                        items = LrView.bind 'restframe_format_items',
                        fill_horizontal = 1,
                    },
                },

                f:row {
                    f:static_text {
                        title = "Motion Tracking:",
                        width = LrView.share 'restframe_label',
                        alignment = 'right',
                    },
                    f:popup_menu {
                        value = LrView.bind 'restframe_motion_mode',
                        items = RestframeRun.MOTION_MODES,
                        fill_horizontal = 1,
                    },
                },

                f:row {
                    f:spacer { width = LrView.share 'restframe_label' },
                    f:checkbox {
                        title = "Photometric exposure equalization",
                        value = LrView.bind 'restframe_exposure_equalize',
                    },
                },

                f:row {
                    f:spacer { width = LrView.share 'restframe_label' },
                    f:checkbox {
                        title = "Overlay live active drifting frame",
                        value = LrView.bind 'restframe_show_live',
                    },
                },
            },
        },
    }
end

function exportServiceProvider.processRenderedPhotos(functionContext, exportContext)
    local options = exportContext.propertyTable
    local progress = exportContext:configureProgress { title = "Restframe PanoGIF Export" }

    local files = {}
    local skipped = 0
    for _, rendition in exportContext:renditions { stopIfCanceled = true } do
        local success, path = rendition:waitForRender()
        if success then
            files[#files + 1] = path
        else
            skipped = skipped + 1
        end
    end
    if #files == 0 or progress:isCanceled() then
        return
    end

    local settings = {}
    for _, field in ipairs(exportServiceProvider.exportPresetFields) do
        settings[field.key:gsub("^restframe_", "")] = options[field.key]
    end
    local tempDir = RestframeInit.getTempDir("export")
    functionContext:addCleanupHandler(function()
        LrFileUtils.delete(tempDir)
    end)

    local baseName = LrPathUtils.removeExtension(LrPathUtils.leafName(files[1])) .. "_restframe"
    local outputPath = RestframeRun.unusedPath(LrPathUtils.parent(files[1]), baseName, settings.format)
    progress:setCaption("Processing with Restframe...")
    local input = RestframeRun.manifest(tempDir, files)
    local done, reason = RestframeRun.execute(input, outputPath, settings, tempDir, progress)
    if not done and reason then
        LrDialogs.message("Restframe Export Error", reason, "critical")
    elseif done and skipped > 0 then
        LrDialogs.message("Restframe Export", RestframeRun.skippedNote(skipped), "warning")
    end
end

return exportServiceProvider
