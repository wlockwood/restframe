@echo off
rem Starts the Restframe build that matches this computer's processor.
setlocal
set "build=x64"
reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v PROCESSOR_ARCHITECTURE 2>nul | find /i "ARM64" >nul && set "build=arm64"
if not exist "%~dp0%build%\restframe-gui.exe" (
    echo Could not find %build%\restframe-gui.exe. Extract the whole zip first, then run this again.
    pause
    exit /b 1
)
start "" "%~dp0%build%\restframe-gui.exe" %*
