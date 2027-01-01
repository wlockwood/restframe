--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
RestframeTask.lua — Asynchronous Task Execution, RAW Rendering & Catalog Re-Import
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

    if #targetPhotos == 0 then
        LrDialogs.message(
            "Restframe PanoGIF",
            "Please select a sequence of photos (burst shots/panning series) or a video clip in the Library grid.",
            "info"
        )
        return
    end

    local isVideo = (#targetPhotos == 1) and (targetPhotos[1]:getRawMetadata('isVideo') == true)
    if not isVideo and #targetPhotos < 2 then
        local confirm = LrDialogs.confirm(
            "Restframe PanoGIF",
            "Only 1 photo is selected. For best results, select a multi-frame burst sequence or panning shot. Continue anyway?",
            "Continue", "Cancel"
        )
        if confirm ~= "ok" then
            return
        end
    end

    -- Dialog property table
    local propertyTable = LrBinding.makePropertyTable()
    propertyTable.mode = "panogif"
    propertyTable.format = isVideo and "mp4" or "gif"
    propertyTable.fps = 24.0
    propertyTable.motion_mode = "hybrid"
    propertyTable.exposure_equalize = true
    propertyTable.show_live = true
    propertyTable.bg_mode = "black"
    propertyTable.add_to_catalog = true
    propertyTable.stack_with_originals = true
    propertyTable.add_keywords = true

    -- Show Dialog
    local action = RestframeDialog.show(propertyTable, isVideo)
    if action ~= "ok" then
        return
    end

    -- Locate restframe-cli executable
    local cliPath = RestframeInit.findExecutable()
    if not cliPath then
        LrDialogs.message(
            "Restframe PanoGIF Error",
            "Could not locate the 'restframe-cli.exe' executable. Please ensure it is compiled in the plugin's bin directory or on PATH.",
            "critical"
        )
        return
    end

    local progress = LrProgressScope {
        title = "Restframe: Preparing Media...",
        caption = "Exporting frames and analyzing motion...",
    }

    local tempDir = RestframeInit.getTempDir(propertyTable.mode)
    local cancelFile = LrPathUtils.child(tempDir, "cancel.token")

    -- Determine Output Directory and Filename
    local firstPhotoPath = targetPhotos[1]:getRawMetadata('path')
    local outputDir = LrPathUtils.parent(firstPhotoPath)
    local baseName = LrPathUtils.removeExtension(LrPathUtils.leafName(firstPhotoPath))
    local ext = propertyTable.format
    if ext == "mp4-h265" then ext = "mp4" end
    if ext == "mov-prores" then ext = "mov" end
    if ext == "tiff" then ext = "tif" end
    if ext == "jpeg" then ext = "jpg" end

    local suffix = (propertyTable.mode == "panorama") and "_panorama" or "_panogif"
    local outputFilename = string.format("%s%s.%s", baseName, suffix, ext)
    local outputPath = LrPathUtils.child(outputDir, outputFilename)

    -- Handle auto-increment if file already exists
    local counter = 1
    while LrFileUtils.exists(outputPath) do
        outputFilename = string.format("%s%s_%d.%s", baseName, suffix, counter, ext)
        outputPath = LrPathUtils.child(outputDir, outputFilename)
        counter = counter + 1
    end

    local inputArgs = ""

    if isVideo then
        -- Direct video path
        progress:setCaption("Configuring video source...")
        inputArgs = string.format('--video "%s"', firstPhotoPath)
    else
        -- Render RAW/Still photos to temporary 16-bit TIFFs using LrExportSession
        progress:setCaption("Rendering RAW photos with Develop settings...")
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
                LrFileUtils.createAllDirectories(tempDir)
                local f = io.open(cancelFile, "w")
                if f then f:write("cancel"); f:close() end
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
            LrDialogs.message("Restframe PanoGIF", "Failed to render source photos for processing.", "critical")
            return
        end

        -- Write manifest file to avoid Windows command line length limit
        local manifestPath = LrPathUtils.child(tempDir, "manifest.txt")
        local manifestFile = io.open(manifestPath, "w")
        if manifestFile then
            for _, fPath in ipairs(exportedFiles) do
                manifestFile:write(fPath .. "\n")
            end
            manifestFile:close()
        end

        inputArgs = string.format('--manifest "%s"', manifestPath)
    end

    -- Build CLI Command
    local cmd = string.format(
        '"%s" %s --output-file "%s" --format %s --mode %s --motion-mode %s --bg-mode %s --fps %.2f --cancel-file "%s"',
        cliPath,
        inputArgs,
        outputPath,
        propertyTable.format,
        propertyTable.mode,
        propertyTable.motion_mode,
        propertyTable.bg_mode,
        propertyTable.fps or 24.0,
        cancelFile
    )

    if propertyTable.exposure_equalize then
        cmd = cmd .. " --exposure-equalize"
    else
        cmd = cmd .. " --no-exposure-equalize"
    end

    if propertyTable.show_live then
        cmd = cmd .. " --show-live"
    else
        cmd = cmd .. " --no-show-live"
    end

    progress:setCaption(string.format("Processing %s with Restframe...", propertyTable.mode:upper()))

    -- Execute CLI process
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
            "Restframe PanoGIF Error",
            string.format("Restframe engine returned exit code %d. Ensure FFmpeg is installed if exporting video/GIF.", exitCode),
            "critical"
        )
        return
    end

    -- Re-import into Lightroom Catalog
    if propertyTable.add_to_catalog then
        catalog:withWriteAccessDo("Add Restframe Output to Catalog", function()
            local newPhoto = catalog:addPhoto(outputPath)
            if newPhoto then
                -- Keyword Tagging
                if propertyTable.add_keywords then
                    local kwRestframe = catalog:createKeyword("Restframe", {}, true, nil, true)
                    local kwPano = catalog:createKeyword(
                        (propertyTable.mode == "panorama") and "Consensus Panorama" or "PanoGIF",
                        {}, true, nil, true
                    )
                    newPhoto:addKeyword(kwRestframe)
                    newPhoto:addKeyword(kwPano)
                end

                -- Stacking with original selection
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
        "Restframe PanoGIF",
        string.format("Successfully created %s:\n%s", propertyTable.mode:upper(), outputPath),
        "info"
    )
end)
