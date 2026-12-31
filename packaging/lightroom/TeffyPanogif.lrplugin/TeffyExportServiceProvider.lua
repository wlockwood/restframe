--[[----------------------------------------------------------------------------
Teffy PanoGIF — Adobe Photoshop Lightroom Classic Plugin
TeffyExportServiceProvider.lua — Export Dialog Integration
------------------------------------------------------------------------------]]

local LrView = import 'LrView'
local LrDialogs = import 'LrDialogs'
local LrFileUtils = import 'LrFileUtils'
local LrPathUtils = import 'LrPathUtils'
local LrTasks = import 'LrTasks'
local LrProgressScope = import 'LrProgressScope'

local TeffyInit = require 'TeffyInit'

local exportServiceProvider = {}

exportServiceProvider.exportPresetProperties = {
    teffy_mode = "panogif",
    teffy_format = "gif",
    teffy_motion_mode = "hybrid",
    teffy_exposure_equalize = true,
    teffy_show_live = true,
    teffy_bg_mode = "black",
    teffy_fps = 24.0,
}

function exportServiceProvider.sectionsForTopOfDialog(f, propertyTable)
    return {
        {
            title = "Teffy PanoGIF Options",
            f:column {
                spacing = f:control_spacing(),

                f:row {
                    f:static_text {
                        title = "Mode:",
                        width = LrView.share 'teffy_label',
                        alignment = 'right',
                    },
                    f:popup_menu {
                        value = LrView.bind 'teffy_mode',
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
                        width = LrView.share 'teffy_label',
                        alignment = 'right',
                    },
                    f:popup_menu {
                        value = LrView.bind 'teffy_format',
                        items = {
                            { title = "Animated GIF (.gif)", value = "gif" },
                            { title = "MP4 Video (.mp4)", value = "mp4" },
                            { title = "QuickTime ProRes (.mov)", value = "mov-prores" },
                            { title = "TIFF Master (.tif)", value = "tiff" },
                            { title = "PNG Image (.png)", value = "png" },
                        },
                        fill_horizontal = 1,
                    },
                },

                f:row {
                    f:static_text {
                        title = "Motion Tracking:",
                        width = LrView.share 'teffy_label',
                        alignment = 'right',
                    },
                    f:popup_menu {
                        value = LrView.bind 'teffy_motion_mode',
                        items = {
                            { title = "Hybrid LK + Trajectory (Recommended)", value = "hybrid" },
                            { title = "Affine Lucas-Kanade", value = "affine" },
                            { title = "Translation Only", value = "translation" },
                        },
                        fill_horizontal = 1,
                    },
                },

                f:row {
                    f:spacer { width = LrView.share 'teffy_label' },
                    f:checkbox {
                        title = "Photometric exposure equalization",
                        value = LrView.bind 'teffy_exposure_equalize',
                    },
                },

                f:row {
                    f:spacer { width = LrView.share 'teffy_label' },
                    f:checkbox {
                        title = "Overlay live active drifting frame",
                        value = LrView.bind 'teffy_show_live',
                    },
                },
            },
        },
    }
end

function exportServiceProvider.processRenderedPhotos(functionContext, exportSession)
    local exportSettings = exportSession.propertyTable
    local progress = exportSession.customProgressScope

    local renderedFiles = {}
    for _, rendition in exportSession:renditions() do
        local success, pathOrMsg = rendition:waitForRender()
        if success then
            table.insert(renderedFiles, pathOrMsg)
        end
    end

    if #renderedFiles == 0 then
        return
    end

    local cliPath = TeffyInit.findExecutable()
    if not cliPath then
        LrDialogs.message("Teffy Export Error", "teffy-cli executable not found.", "critical")
        return
    end

    local tempDir = TeffyInit.getTempDir("export")
    local manifestPath = LrPathUtils.child(tempDir, "manifest.txt")
    local manifestFile = io.open(manifestPath, "w")
    if manifestFile then
        for _, p in ipairs(renderedFiles) do
            manifestFile:write(p .. "\n")
        end
        manifestFile:close()
    end

    local firstFile = renderedFiles[1]
    local outputDir = LrPathUtils.parent(firstFile)
    local baseName = LrPathUtils.removeExtension(LrPathUtils.leafName(firstFile))
    local ext = exportSettings.teffy_format or "gif"
    if ext == "mov-prores" then ext = "mov" end
    if ext == "tiff" then ext = "tif" end

    local outPath = LrPathUtils.child(outputDir, string.format("%s_teffy.%s", baseName, ext))

    local cmd = string.format(
        '"%s" --manifest "%s" --output-file "%s" --format %s --mode %s --motion-mode %s --bg-mode %s --fps %.2f',
        cliPath,
        manifestPath,
        outPath,
        exportSettings.teffy_format or "gif",
        exportSettings.teffy_mode or "panogif",
        exportSettings.teffy_motion_mode or "hybrid",
        exportSettings.teffy_bg_mode or "black",
        exportSettings.teffy_fps or 24.0
    )

    if exportSettings.teffy_exposure_equalize then
        cmd = cmd .. " --exposure-equalize"
    else
        cmd = cmd .. " --no-exposure-equalize"
    end

    if exportSettings.teffy_show_live then
        cmd = cmd .. " --show-live"
    else
        cmd = cmd .. " --no-show-live"
    end

    progress:setCaption("Assembling PanoGIF with Teffy...")
    LrTasks.execute(cmd)

    LrFileUtils.delete(tempDir)
end

return exportServiceProvider
