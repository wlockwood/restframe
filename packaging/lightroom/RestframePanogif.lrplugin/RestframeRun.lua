--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
RestframeRun.lua — Everything the menu commands and the export service share
------------------------------------------------------------------------------]]

local LrApplication = import 'LrApplication'
local LrBinding = import 'LrBinding'
local LrDialogs = import 'LrDialogs'
local LrExportSession = import 'LrExportSession'
local LrFileUtils = import 'LrFileUtils'
local LrFunctionContext = import 'LrFunctionContext'
local LrPathUtils = import 'LrPathUtils'
local LrProgressScope = import 'LrProgressScope'
local LrTasks = import 'LrTasks'

local RestframeInit = require 'RestframeInit'

local RestframeRun = {}

--- What each mode can make, the usual choice first.
local FORMATS = {
    panogif = {
        { title = "Animated GIF (.gif)", value = "gif" },
        { title = "MP4 Video (H.264 / AAC Audio)", value = "mp4" },
        { title = "MP4 Video (H.265 / HEVC)", value = "mp4-h265" },
        { title = "QuickTime MOV (ProRes 422 HQ)", value = "mov-prores" },
    },
    panorama = {
        { title = "TIFF Master (.tif)", value = "tiff" },
        { title = "PNG Image (.png)", value = "png" },
        { title = "JPEG Image (.jpg)", value = "jpeg" },
    },
}

local EXTENSIONS = {
    ["gif"] = "gif",
    ["mp4"] = "mp4",
    ["mp4-h265"] = "mp4",
    ["mov-prores"] = "mov",
    ["tiff"] = "tif",
    ["png"] = "png",
    ["jpeg"] = "jpg",
}

RestframeRun.MOTION_MODES = {
    { title = "Hybrid LK + Trajectory (Recommended)", value = "hybrid" },
    { title = "Affine Lucas-Kanade", value = "affine" },
}

--- Keep `format_items` and the chosen format in step with the mode.
-- @param prefix What the names of the settings start with, if anything
function RestframeRun.followMode(settings, prefix)
    prefix = prefix or ""
    local function update()
        local items = FORMATS[settings[prefix .. 'mode']] or FORMATS.panogif
        local known = false
        for _, item in ipairs(items) do
            known = known or item.value == settings[prefix .. 'format']
        end
        settings[prefix .. 'format_items'] = items
        if not known then
            settings[prefix .. 'format'] = items[1].value
        end
    end
    settings:addObserver(prefix .. 'mode', update)
    update()
end

--- A path in `folder` for this format that no file has yet.
function RestframeRun.unusedPath(folder, baseName, format)
    local extension = EXTENSIONS[format]
    local path = LrPathUtils.child(folder, string.format("%s.%s", baseName, extension))
    local counter = 1
    while LrFileUtils.exists(path) do
        path = LrPathUtils.child(folder, string.format("%s_%d.%s", baseName, counter, extension))
        counter = counter + 1
    end
    return path
end

--- Quote an argument for the shell that `LrTasks.execute` uses. A Unix shell
-- would take `$` and backticks between double quotes for commands.
local function quote(text)
    if WIN_ENV then
        return '"' .. text .. '"'
    end
    return "'" .. text:gsub("'", "'\\''") .. "'"
end

--- Listing the pictures in a file keeps the command short enough for Windows.
function RestframeRun.manifest(tempDir, files)
    local path = LrPathUtils.child(tempDir, "manifest.txt")
    local file = assert(io.open(path, "w"))
    for _, name in ipairs(files) do
        file:write(name .. "\n")
    end
    file:close()
    return "--manifest " .. quote(path)
end

--- Run the engine and wait for it. Must be called from a task.
-- @param input The argument that names the source
-- @param settings mode, format, motion_mode, bg_mode, exposure_equalize,
--                 show_live, and fps (0 or nil keeps the speed of the source)
-- @return true if the output is there, and otherwise nil and the reason, which
--         is nil as well if the user cancelled
function RestframeRun.execute(input, outputPath, settings, tempDir, progress)
    local cancelFile = LrPathUtils.child(tempDir, "cancel.token")
    local logFile = LrPathUtils.child(tempDir, "errors.txt")
    local parts = {
        quote(RestframeInit.findExecutable()),
        input,
        "--output-file " .. quote(outputPath),
        "--format " .. settings.format,
        "--mode " .. settings.mode,
        "--motion-mode " .. settings.motion_mode,
        "--bg-mode " .. settings.bg_mode,
        settings.exposure_equalize and "--exposure-equalize" or "--no-exposure-equalize",
        settings.show_live and "--show-live" or "--no-show-live",
        "--cancel-file " .. quote(cancelFile),
    }
    if settings.mode ~= "panorama" and (settings.fps or 0) > 0 then
        parts[#parts + 1] = string.format("--fps %.2f", settings.fps)
    end
    parts[#parts + 1] = "2> " .. quote(logFile)
    local command = table.concat(parts, " ")
    if WIN_ENV then
        -- cmd.exe takes away the first and the last quote of what it is given.
        command = '"' .. command .. '"'
    end

    -- `LrTasks.execute` holds up this task until the engine is done, so another
    -- one has to pass on the Cancel button.
    local finished = false
    LrTasks.startAsyncTask(function()
        while not finished do
            if progress:isCanceled() then
                local file = io.open(cancelFile, "w")
                if file then
                    file:write("cancel")
                    file:close()
                end
                return
            end
            LrTasks.sleep(0.2)
        end
    end)
    local ran, exitCode = LrTasks.pcall(LrTasks.execute, command)
    finished = true

    if progress:isCanceled() then
        if LrFileUtils.exists(outputPath) then
            LrFileUtils.delete(outputPath)
        end
        return nil
    end
    if ran and exitCode == 0 and LrFileUtils.exists(outputPath) then
        return true
    end
    local log = io.open(logFile, "r")
    local said = log and log:read("*a") or ""
    if log then
        log:close()
    end
    if said:find("%S") then
        return nil, said:sub(-600)
    end
    return nil, string.format("The engine stopped with code %s.", tostring(exitCode))
end

function RestframeRun.skippedNote(count)
    return string.format("Photos that could not be rendered and are missing from the result: %d", count)
end

--- Render photos with their Develop settings into `tempDir`.
-- @return The files, or nil if the user cancelled
local function renderPhotos(photos, tempDir, progress)
    local session = LrExportSession {
        photosToExport = photos,
        exportSettings = {
            LR_export_destinationType = "specificFolder",
            LR_export_destinationPathPrefix = tempDir,
            LR_export_useSubfolder = false,
            LR_collisionHandling = "rename",
            LR_format = "TIFF",
            LR_export_colorSpace = "sRGB",
            LR_export_bitDepth = 16,
            LR_tiff_compressionMethod = "compressionMethod_LZW",
            LR_size_doConstrain = false,
            LR_outputSharpeningOn = false,
            LR_reimportExportedPhoto = false,
        },
    }
    local files = {}
    for _, rendition in session:renditions() do
        if progress:isCanceled() then
            return nil
        end
        local success, path = rendition:waitForRender()
        if success then
            files[#files + 1] = path
        end
    end
    return files
end

--- Add the output to the catalog, as the settings ask.
local function addToCatalog(catalog, path, original, settings)
    local photo
    local keywords = {}
    catalog:withWriteAccessDo("Add Restframe Output to Catalog", function()
        if settings.stack_with_originals then
            photo = catalog:addPhoto(path, original, 'above')
        else
            photo = catalog:addPhoto(path)
        end
        if settings.add_keywords then
            local kind = settings.mode == "panorama" and "Consensus Panorama" or "PanoGIF"
            for _, name in ipairs { "Restframe", kind } do
                keywords[#keywords + 1] = catalog:createKeyword(name, {}, true, nil, true)
            end
        end
    end, { timeout = 30 })
    -- What was made above can only be used once that access has ended.
    if photo and #keywords > 0 then
        catalog:withWriteAccessDo("Tag Restframe Output", function()
            for _, keyword in ipairs(keywords) do
                photo:addKeyword(keyword)
            end
        end, { timeout = 30 })
    end
end

--- The whole of a menu command: ask, render, run the engine, add the result.
-- @param title What the messages are headed with
-- @param suffix What the name of the output ends with
-- @param defaults Settings that differ from the usual ones
function RestframeRun.fromSelection(title, suffix, defaults)
    LrFunctionContext.postAsyncTaskWithContext(title, function(context)
        LrDialogs.attachErrorDialogToFunctionContext(context)
        local RestframeDialog = require 'RestframeDialog'

        local catalog = LrApplication.activeCatalog()
        local photos = catalog:getTargetPhotos()
        local isVideo = #photos == 1 and photos[1]:getRawMetadata('isVideo') == true
        if #photos < 2 and not isVideo then
            LrDialogs.message(
                title,
                "Please select two or more photos (burst shots or a panning series), or one video clip, in the Library grid.",
                "info"
            )
            return
        end

        local settings = LrBinding.makePropertyTable(context)
        settings.mode = "panogif"
        settings.format = isVideo and "mp4" or "gif"
        settings.fps = isVideo and 0 or 24
        settings.motion_mode = "hybrid"
        settings.exposure_equalize = true
        settings.show_live = true
        settings.bg_mode = "black"
        settings.add_to_catalog = true
        settings.stack_with_originals = true
        settings.add_keywords = true
        for key, value in pairs(defaults) do
            settings[key] = value
        end
        RestframeRun.followMode(settings)
        if RestframeDialog.show(settings, isVideo) ~= "ok" then
            return
        end

        local progress = LrProgressScope {
            title = title,
            caption = "Preparing...",
            functionContext = context,
        }
        local tempDir = RestframeInit.getTempDir(settings.mode)
        context:addCleanupHandler(function()
            LrFileUtils.delete(tempDir)
        end)

        local firstPath = photos[1]:getRawMetadata('path')
        local input = "--video " .. quote(firstPath)
        local skipped = 0
        if not isVideo then
            progress:setCaption("Rendering photos with Develop settings...")
            local files = renderPhotos(photos, tempDir, progress)
            if not files then
                return
            end
            if #files == 0 then
                LrDialogs.message(title, "Lightroom could not render the selected photos.", "critical")
                return
            end
            skipped = #photos - #files
            input = RestframeRun.manifest(tempDir, files)
        end

        local baseName = LrPathUtils.removeExtension(LrPathUtils.leafName(firstPath)) .. suffix[settings.mode]
        local outputPath = RestframeRun.unusedPath(LrPathUtils.parent(firstPath), baseName, settings.format)
        progress:setCaption("Processing with Restframe...")
        local done, reason = RestframeRun.execute(input, outputPath, settings, tempDir, progress)
        progress:done()
        if not done then
            if reason then
                LrDialogs.message(title .. " Error", reason, "critical")
            end
            return
        end

        local report = "Created " .. outputPath
        if skipped > 0 then
            report = report .. "\n\n" .. RestframeRun.skippedNote(skipped)
        end
        if settings.add_to_catalog then
            local added, problem = LrTasks.pcall(addToCatalog, catalog, outputPath, photos[1], settings)
            if not added then
                report = report .. "\n\nLightroom could not add it to the catalog: " .. tostring(problem)
            end
        end
        LrDialogs.message(title, report, "info")
    end)
end

return RestframeRun
