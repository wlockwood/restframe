@echo off
rem Keeps the AI models off the graphics processor.
set "RESTFRAME_ML_DEVICE=cpu"
start "" "%~dp0restframe-gui.exe" %*
