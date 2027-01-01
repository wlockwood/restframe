Restframe for Windows, with the AI models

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

The AI models track the camera and keep people out of the background. They
are on by default and run on your computer: no video is uploaded. They use
the graphics processor, or the CPU if that does not work. If Restframe closes
by itself or its masks look wrong, double-click "Restframe (AI on CPU).cmd"
instead. "Check AI devices.cmd" shows how fast each processor is.

Keep the models folder and the .dll files beside restframe-gui.exe.

restframe-cli.exe is the command-line version. Run it with --help.

Restframe is licensed under MIT or Apache-2.0, at your option. The licenses
folder covers the AI models, ONNX Runtime, DirectML and the open-source
packages inside Restframe.
