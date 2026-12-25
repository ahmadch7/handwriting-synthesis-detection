@echo off
rem V11: build, shortcut audit, train, export, cut the new test pages, score and judge. Log: outputs\v11\run.log
cd /d C:\Users\Ahmad\Documents\hwsd
set PYTHONUTF8=1
set PYTHONPATH=scripts;src
set PY=.venv\Scripts\python.exe
set LOG=outputs\v11\run.log
echo [%TIME%] build >> %LOG%
%PY% -u scripts\v11_build.py >> %LOG% 2>&1 || goto bad
echo [%TIME%] audit >> %LOG%
%PY% scripts\shortcut_check.py --data data\v11 --eval-split val --normalize --max-auc 0.80 >> %LOG% 2>&1 || goto bad
echo [%TIME%] train >> %LOG%
%PY% -u scripts\train_detector.py --data data\v11 --init checkpoints\detector_v10.pt --epochs 8 --lr 2e-4 --ema 0.999 --num-workers 10 --photo-grey-aug 0.3 --res-aug 0.3 --out checkpoints\detector_v11.pt --metrics-out outputs\v11\metrics.json >> %LOG% 2>&1 || goto bad
echo [%TIME%] export >> %LOG%
%PY% scripts\export_onnx.py checkpoints\detector_v11.pt outputs\onnx\detector_v11.onnx >> %LOG% 2>&1 || goto bad
echo [%TIME%] TRAINED >> %LOG%
exit /b 0
:bad
echo [%TIME%] FAILED >> %LOG%
exit /b 1
