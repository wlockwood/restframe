--[[----------------------------------------------------------------------------
Teffy PanoGIF — Adobe Photoshop Lightroom Classic Plugin
TeffyInit.lua — Environment and Binary Location Utilities
------------------------------------------------------------------------------]]

local LrPathUtils = import 'LrPathUtils'
local LrFileUtils = import 'LrFileUtils'

local TeffyInit = {}

--- Locate the compiled `teffy-cli.exe` executable.
-- Checks:
-- 1. Bundled in plugin: `TeffyPanogif.lrplugin/bin/win/teffy-cli.exe` or `bin/teffy-cli.exe`
-- 2. Development target paths: `target/release/teffy-cli.exe` or `target/debug/teffy-cli.exe`
-- 3. System PATH fallback ("teffy-cli.exe" / "teffy-cli")
function TeffyInit.findExecutable()
    local isWindows = (WIN_ENV == true) or (LrPathUtils.getStandardFilePath('appData'):find('\\') ~= nil)
    local exeName = isWindows and "teffy-cli.exe" or "teffy-cli"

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
function TeffyInit.getTempDir(prefix)
    local tempRoot = LrPathUtils.getStandardFilePath('temp')
    local id = string.format("teffy_%s_%d_%d", prefix or "task", os.time(), math.random(1000, 9999))
    local dir = LrPathUtils.child(tempRoot, id)
    LrFileUtils.createAllDirectories(dir)
    return dir
end

return TeffyInit
