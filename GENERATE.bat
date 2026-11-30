@echo off
REM Writes text in your handwriting style with One-DM. Results go in the outputs folder.
cd /d "%~dp0"
echo Generating handwriting. First run loads the model and can take a few minutes.
.venv\Scripts\python.exe scripts\generate.py 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath generate.log"
echo.
echo DONE. Open the outputs folder and look at SHEET.png, then tell Claude.
pause
