@echo off
rem Keeps the ML models off the graphics processor.
set "RESTFRAME_ML_DEVICE=cpu"
call "%~dp0Restframe.cmd" %*
