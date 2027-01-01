Restframe for Windows

1. Extract the whole zip.
2. Double-click "Install FFmpeg.cmd". Restframe needs FFmpeg, a free video
   tool, to open and export video. Skip this if you already have it.
   You can also put ffmpeg.exe and ffprobe.exe in this folder yourself.
3. Double-click restframe-gui.exe.

Restframe is not signed, so Windows may show a "Windows protected your PC"
message. Choose "More info", then "Run anyway".

If you get a message that the program cannot run on your PC, you have the
download for the other kind of processor. Most computers need "x64".
Computers with a Snapdragon processor need "arm64".

If the window does not open on a Snapdragon computer, install the "OpenCL,
OpenGL and Vulkan Compatibility Pack" from the Microsoft Store and try again.

When it first starts, Restframe downloads its AI models, about 90 MB. They
track the camera and keep people out of the background. They run on your
computer, and your videos are never uploaded. You can stop the download, or
turn it off in Settings. Restframe then uses its built-in tracking.

If Restframe closes by itself or people are not removed well, double-click
"Restframe (AI on CPU).cmd" instead. It keeps the AI off the graphics
processor. "Check AI devices.cmd" shows how fast each processor is.

Keep the .dll files beside restframe-gui.exe.

restframe-cli.exe is the command-line version. Run it with --help.

Restframe is licensed under MIT or Apache-2.0, at your option. The licenses
folder covers the open-source packages inside it.
