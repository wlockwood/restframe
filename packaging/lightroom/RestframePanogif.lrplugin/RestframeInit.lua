--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
RestframeInit.lua — Environment and Binary Location Utilities
------------------------------------------------------------------------------]]

local LrPathUtils = import 'LrPathUtils'
local LrFileUtils = import 'LrFileUtils'

local RestframeInit = {}

--- Locate the compiled `restframe-cli.exe` executable.
-- Checks:
-- 1. Bundled in plugin: `RestframePanogif.lrplugin/bin/win/restframe-cli.exe` or `bin/restframe-cli.exe`
-- 2. Development target paths: `target/release/restframe-cli.exe` or `target/debug/restframe-cli.exe`
-- 3. System PATH fallback ("restframe-cli.exe" / "restframe-cli")
function RestframeInit.findExecutable()
    local isWindows = (WIN_ENV == true) or (LrPathUtils.getStandardFilePath('appData'):find('\\') ~= nil)
    local exeName = isWindows and "restframe-cli.exe" or "restframe-cli"

    -- 1. Check inside plugin bundle
    if _PLUGIN and _PLUGIN.path then
        local pluginRoot = _PLUGIN.path
        local candidates = {
            LrPathUtils.child(LrPathUtils.child(LrPathUtils.child(pluginRoot, "bin"), "win"), exeName),
            LrPathUtils.child(LrPathUtils.child(pluginRoot, "bin"), exeName),
            LrPathUtils.child(pluginRoot, exeName),
        }
        for _, path in ipairs(candidates) do
            if LrFileUtils.exists(path) == 'file' then
                return path
            end
        end

        -- 2. Check parent dev folders (if running directly from source tree)
        local devParent = LrPathUtils.parent(LrPathUtils.parent(pluginRoot))
        if devParent then
            local devCandidates = {
                LrPathUtils.child(LrPathUtils.child(LrPathUtils.child(devParent, "target"), "release"), exeName),
                LrPathUtils.child(LrPathUtils.child(LrPathUtils.child(devParent, "target"), "debug"), exeName),
            }
            for _, path in ipairs(devCandidates) do
                if LrFileUtils.exists(path) == 'file' then
                    return path
                end
            end
        end
    end

    -- 3. Return bare executable name to rely on system PATH
    return exeName
end

--- Get a temporary working directory unique to this invocation.
function RestframeInit.getTempDir(prefix)
    local tempRoot = LrPathUtils.getStandardFilePath('temp')
    local id = string.format("restframe_%s_%d_%d", prefix or "task", os.time(), math.random(1000, 9999))
    local dir = LrPathUtils.child(tempRoot, id)
    LrFileUtils.createAllDirectories(dir)
    return dir
end

return RestframeInit
