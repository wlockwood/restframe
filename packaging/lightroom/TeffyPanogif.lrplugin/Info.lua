--[[----------------------------------------------------------------------------
Teffy PanoGIF — Adobe Photoshop Lightroom Classic Plugin
Info.lua — Plugin Manifest & Hook Definitions
------------------------------------------------------------------------------]]

return {
    LrSdkVersion = 11.0,
    LrSdkMinimumVersion = 6.0,
    LrToolkitIdentifier = 'com.teffy.panogif',
    LrPluginName = 'Teffy PanoGIF & Panorama',
    LrPluginInfoUrl = 'https://github.com/teffy/teffy',

    -- Library Menu: File > Plugin Extras / Library > Plugin Extras
    LrLibraryMenuItems = {
        {
            title = "Create PanoGIF with Teffy...",
            file = "TeffyTask.lua",
        },
        {
            title = "Create Consensus Panorama with Teffy...",
            file = "TeffyPanoramaTask.lua",
        },
    },

    -- Export Menu: File > Export with Preset / File > Plugin Extras
    LrExportMenuItems = {
        {
            title = "Create PanoGIF with Teffy...",
            file = "TeffyTask.lua",
        },
    },

    -- Export Service Provider (for standard File > Export dialog)
    LrExportServiceProvider = {
        title = "Teffy PanoGIF Export",
        file = "TeffyExportServiceProvider.lua",
    },

    VERSION = { major = 1, minor = 0, revision = 0, build = 1 },
}
