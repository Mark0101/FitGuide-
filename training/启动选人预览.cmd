@echo off
"%~dp0..\work\video-python312\Scripts\python.exe" -B -u "%~dp0rtmw_target_preview.py"
if errorlevel 1 pause
