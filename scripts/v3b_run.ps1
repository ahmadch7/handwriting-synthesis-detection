Set-Location C:\Users\Ahmad\Documents\hwsd
while (-not (Test-Path outputs\m7\done.txt)) { Start-Sleep 10 }
& .venv\Scripts\python.exe scripts\train_detector.py --data data\m7_v3 --epochs 12 --res-aug 0.5 --out checkpoints\detector_v3b.pt --metrics-out outputs\m7b\metrics.json *> outputs\m7b\train.log
& .venv\Scripts\python.exe scripts\v2_compare.py --model v3b --table *> outputs\m7b\compare.log
"V3B_ALL_DONE" | Out-File outputs\m7b\done.txt
