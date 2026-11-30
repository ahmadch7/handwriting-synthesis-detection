@echo off
echo Downloading One-DM and its model files. This can take 10-30 minutes.
echo Leave this window open until it says DONE.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_m2.ps1"
echo.
echo DONE. Tell Claude.
pause
