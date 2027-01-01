Restframe for Windows (x64 and Arm64)

1. Extract the whole zip.
2. Install FFmpeg, which Restframe needs to open and export video:

       winget install Gyan.FFmpeg

   Or put ffmpeg.exe and ffprobe.exe in the x64 or arm64 folder, whichever
   your computer uses.
3. Double-click Restframe.cmd. It starts the version made for your processor.

These programs are not signed, so Windows may show a "Windows protected your
PC" message. Choose "More info", then "Run anyway".

If the window does not open on an Arm64 computer, install the "OpenCL, OpenGL
and Vulkan Compatibility Pack" from the Microsoft Store and try again.

The command-line version is restframe-cli.exe in the same folders.

The ML tracker and masks are included and on by default. They run on the
graphics processor, or on the CPU if that does not work. If Restframe closes
by itself or its masks look wrong, try "Restframe (AI on CPU).cmd" instead.

Keep the models folder beside the x64 and arm64 folders.

This copy is for your own use. SuperPoint, LightGlue and MODNet have their own
licenses, so check those before you pass it on. The licenses folder covers
ONNX Runtime and DirectML.
