@echo off
REM One-click: clean your handwriting photos, run tests, save code to GitHub.
REM Note for editing: never put a greater-than sign in an echo line - cmd treats it as write-to-file.
cd /d "%~dp0"

REM Clean up a stray FILE named data\real\ahmad left by an earlier buggy version.
if exist "data\real\ahmad" if not exist "data\real\ahmad\" del "data\real\ahmad"

echo [1/3] Processing photos from data\raw_photos into data\real\ahmad
.venv\Scripts\python.exe scripts\preprocess_folder.py data\raw_photos data\real\ahmad
if errorlevel 1 (
  echo PHOTO PROCESSING FAILED - tell Claude.
  pause
  exit /b 1
)

echo [2/3] Running tests
.venv\Scripts\python.exe -m pytest -q
if errorlevel 1 (
  echo TESTS FAILED - not pushing. Tell Claude.
  pause
  exit /b 1
)

echo [3/3] Saving to GitHub
REM Identity for commits in this repo (fresh Git install has none).
git config user.name "Ahmad Chahoud"
git config user.email "ahmadchahoud2007@gmail.com"
git add -A
git commit -m "Update from desktop"
git push
echo DONE
pause
