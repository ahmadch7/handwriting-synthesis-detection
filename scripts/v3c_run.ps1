Set-Location C:\Users\Ahmad\Documents\hwsd
& .venv\Scripts\python.exe scripts\train_detector.py --data data\m7_v3c --epochs 12 --out checkpoints\detector_v3c.pt --metrics-out outputs\m7c\metrics.json *> outputs\m7c\train.log
foreach($d in @(@('data/m5_mix','onedm'),@('data/m5_fontB','fontB'),@('data/m5_constant','constant'),@('data/m6_vatr','vatr'))){ & .venv\Scripts\python.exe scripts\eval_detector.py --data $d[0] --split test --name "v3c_$($d[1])" --ckpt checkpoints/detector_v3c.pt --m4-metrics outputs/m7c/metrics.json *>> outputs\m7c\centre.log }
& .venv\Scripts\python.exe scripts\v2_compare.py --model v3c --table *> outputs\m7c\compare.log
"V3C_ALL_DONE" | Out-File outputs\m7c\done.txt