--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
RestframePanoramaTask.lua — Shortcut for Creating Consensus Panoramas
------------------------------------------------------------------------------]]

local LrApplication = import 'LrApplication'
local LrTasks = import 'LrTasks'
local LrProgressScope = import 'LrProgressScope'
local LrDialogs = import 'LrDialogs'
local LrFileUtils = import 'LrFileUtils'
local LrPathUtils = import 'LrPathUtils'
local LrExportSession = import 'LrExportSession'
local LrBinding = import 'LrBinding'

local RestframeInit = require 'RestframeInit'
local RestframeDialog = require 'RestframeDialog'

LrTasks.startAsyncTask(function()
    local catalog = LrApplication.activeCatalog()
    local targetPhotos = catalog:getTargetPhotos()

    if #targetPhotos < 2 then
        LrDialogs.message(
            "Restframe Consensus Panorama",
            "Please select two or more overlapping photos or a video clip in the Library grid.",
            "info"
        )
        return
    end

    local propertyTable = LrBinding.makePropertyTable()
    propertyTable.mode = "panorama"
    propertyTable.format = "tiff"
    propertyTable.fps = 24.0
    propertyTable.motion_mode = "hybrid"
    propertyTable.exposure_equalize = true
    propertyTable.show_live = false
    propertyTable.bg_mode = "transparent"
    propertyTable.add_to_catalog = true
    propertyTable.stack_with_originals = true
    propertyTable.add_keywords = true

    local action = RestframeDialog.show(propertyTable, false)
    if action ~= "ok" then
        return
    end

    local cliPath = RestframeInit.findExecutable()
    if not cliPath then
        LrDialogs.message(
            "Restframe Panorama Error",
            "Could not locate the 'restframe-cli.exe' executable. Please ensure it is built in the plugin's bin directory or on PATH.",
            "critical"
        )
        return
    end

    local progress = LrProgressScope {
        title = "Restframe: Rendering Consensus Panorama...",
        caption = "Exporting RAW frames...",
    }

    local tempDir = RestframeInit.getTempDir("panorama")
    local cancelFile = LrPathUtils.child(tempDir, "cancel.token")

    local firstPhotoPath = targetPhotos[1]:getRawMetadata('path')
    local outputDir = LrPathUtils.parent(firstPhotoPath)
    local baseName = LrPathUtils.removeExtension(LrPathUtils.leafName(firstPhotoPath))
    local ext = (propertyTable.format == "tiff") and "tif" or propertyTable.format
    local outputFilename = string.format("%s_consensus_panorama.%s", baseName, ext)
    local outputPath = LrPathUtils.child(outputDir, outputFilename)

    local counter = 1
    while LrFileUtils.exists(outputPath) do
        outputFilename = string.format("%s_consensus_panorama_%d.%s", baseName, counter, ext)
        outputPath = LrPathUtils.child(outputDir, outputFilename)
        counter = counter + 1
    end

    local exportSettings = {
        LR_export_destinationType = "specificFolder",
        LR_export_destinationPathPrefix = tempDir,
        LR_export_useSubfolder = false,
        LR_format = "TIFF",
        LR_export_colorSpace = "sRGB",
        LR_export_bitDepth = "16",
        LR_export_compression = "LZW",
        LR_size_doConstrain = false,
        LR_outputSharpeningOn = false,
        LR_reimportExportedPhoto = false,
    }

    local exportSession = LrExportSession {
        photosToExport = targetPhotos,
        exportSettings = exportSettings,
    }

    local exportedFiles = {}
    for _, rendition in exportSession:renditions() do
        if progress:isCanceled() then
            progress:done()
            LrFileUtils.delete(tempDir)
            return
        end
        local success, pathOrMsg = rendition:waitForRender()
        if success then
            table.insert(exportedFiles, pathOrMsg)
        end
    end

    if #exportedFiles == 0 then
        progress:done()
        LrFileUtils.delete(tempDir)
        LrDialogs.message("Restframe Panorama", "Failed to render source photos for processing.", "critical")
        return
    end

    local manifestPath = LrPathUtils.child(tempDir, "manifest.txt")
    local manifestFile = io.open(manifestPath, "w")
    if manifestFile then
        for _, fPath in ipairs(exportedFiles) do
            manifestFile:write(fPath .. "\n")
        end
        manifestFile:close()
    end

    local cmd = string.format(
        '"%s" --manifest "%s" --output-file "%s" --format %s --mode panorama --motion-mode %s --bg-mode %s --cancel-file "%s"',
        cliPath,
        manifestPath,
        outputPath,
        propertyTable.format,
        propertyTable.motion_mode,
        propertyTable.bg_mode,
        cancelFile
    )

    if propertyTable.exposure_equalize then
        cmd = cmd .. " --exposure-equalize"
    else
        cmd = cmd .. " --no-exposure-equalize"
    end

    progress:setCaption("Computing consensus panorama projection...")
    local exitCode = LrTasks.execute(cmd)

    if progress:isCanceled() then
        local f = io.open(cancelFile, "w")
        if f then f:write("cancel"); f:close() end
        progress:done()
        LrFileUtils.delete(tempDir)
        return
    end

    progress:done()
    LrFileUtils.delete(tempDir)

    if exitCode ~= 0 or not LrFileUtils.exists(outputPath) then
        LrDialogs.message(
            "Restframe Panorama Error",
            string.format("Restframe engine returned exit code %d.", exitCode),
            "critical"
        )
        return
    end

    if propertyTable.add_to_catalog then
        catalog:withWriteAccessDo("Add Consensus Panorama to Catalog", function()
            local newPhoto = catalog:addPhoto(outputPath)
            if newPhoto then
                if propertyTable.add_keywords then
                    local kwRestframe = catalog:createKeyword("Restframe", {}, true, nil, true)
                    local kwPano = catalog:createKeyword("Consensus Panorama", {}, true, nil, true)
                    newPhoto:addKeyword(kwRestframe)
                    newPhoto:addKeyword(kwPano)
                end

                if propertyTable.stack_with_originals and #targetPhotos > 0 then
                    local stackItems = { newPhoto }
                    for _, p in ipairs(targetPhotos) do
                        table.insert(stackItems, p)
                    end
                    catalog:stackPhotos(stackItems)
                end
            end
        end)
    end

    LrDialogs.showBeep()
    LrDialogs.message(
        "Restframe Panorama",
        string.format("Successfully created Consensus Panorama:\n%s", outputPath),
        "info"
    )
end)
