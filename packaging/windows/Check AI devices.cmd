@echo off
rem Shows which processors can run the AI models, and how fast each one is.
setlocal
set "build=x64"
reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v PROCESSOR_ARCHITECTURE 2>nul | find /i "ARM64" >nul && set "build=arm64"
echo Checking. This takes up to a minute.
echo.
"%~dp0%build%\restframe-cli.exe" --ml-check
echo.
pause
