@echo off
rem Installs FFmpeg, which Restframe needs to open and export video.
where ffmpeg >nul 2>nul && where ffprobe >nul 2>nul && (
    echo FFmpeg is already installed.
    pause
    exit /b 0
)
where winget >nul 2>nul || (
    echo This computer has no winget, the Windows package manager.
    echo Get FFmpeg from https://ffmpeg.org/download.html instead, and put
    echo ffmpeg.exe and ffprobe.exe in this folder.
    pause
    exit /b 1
)
winget install --id Gyan.FFmpeg --exact
echo.
echo If that worked, close Restframe if it is open and start it again.
pause
