@echo off
REM Starts the Handwriting Synthesis and Detection app and opens it in your browser.
cd /d "%~dp0"
echo Starting the app... leave this window open while you use it. Close it to stop the app.
start "" cmd /c "timeout /t 12 /nobreak >nul && start http://127.0.0.1:7860"
.venv\Scripts\python.exe app\app.py
