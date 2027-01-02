--[[----------------------------------------------------------------------------
Restframe PanoGIF — Adobe Photoshop Lightroom Classic Plugin
Info.lua — Plugin Manifest & Hook Definitions
------------------------------------------------------------------------------]]

return {
    LrSdkVersion = 11.0,
    LrSdkMinimumVersion = 6.0,
    LrToolkitIdentifier = 'com.restframe.panogif',
    LrPluginName = 'Restframe PanoGIF & Panorama',
    LrPluginInfoUrl = 'https://github.com/wlockwood/restframe',

    -- Library Menu: File > Plugin Extras / Library > Plugin Extras
    LrLibraryMenuItems = {
        {
            title = "Create PanoGIF with Restframe...",
            file = "RestframeTask.lua",
        },
        {
            title = "Create Consensus Panorama with Restframe...",
            file = "RestframePanoramaTask.lua",
        },
    },

    -- Export Menu: File > Export with Preset / File > Plugin Extras
    LrExportMenuItems = {
        {
            title = "Create PanoGIF with Restframe...",
            file = "RestframeTask.lua",
        },
    },

    -- Export Service Provider (for standard File > Export dialog)
    LrExportServiceProvider = {
        title = "Restframe PanoGIF Export",
        file = "RestframeExportServiceProvider.lua",
    },

    VERSION = { major = 1, minor = 0, revision = 0, build = 1 },
}
