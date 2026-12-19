Set-Location C:\Users\Ahmad\Documents\hwsd
& .venv\Scripts\python.exe scripts\train_detector.py --data data\m7_v3 --epochs 12 --out checkpoints\detector_v3.pt --metrics-out outputs\m7\metrics.json *> outputs\m7\train.log
& .venv\Scripts\python.exe scripts\v2_compare.py --model v3 --table *> outputs\m7\compare.log
"V3_ALL_DONE" | Out-File outputs\m7\done.txt
