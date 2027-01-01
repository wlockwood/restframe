@echo off
rem Shows which processors can run the AI models, and how fast each one is.
echo Checking. This takes up to a minute.
echo.
"%~dp0restframe-cli.exe" --ml-check
echo.
pause
