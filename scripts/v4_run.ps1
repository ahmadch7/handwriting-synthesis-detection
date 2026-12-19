Set-Location C:\Users\Ahmad\Documents\hwsd
& .venv\Scripts\python.exe scripts\train_detector.py --data data\m5_mix --epochs 12 --photo-aug 0.5 --out checkpoints\detector_v4.pt --metrics-out outputs\m8\metrics.json *> outputs\m8\train.log
& .venv\Scripts\python.exe scripts\sim_rephoto.py checkpoints/detector_v4.pt outputs/m8/metrics.json v4 *> outputs\m8\sim.log
foreach($d in @(@('data/m5_mix','onedm'),@('data/m5_fontB','fontB'),@('data/m5_constant','constant'),@('data/m6_vatr','vatr'))){ & .venv\Scripts\python.exe scripts\eval_detector.py --data $d[0] --split test --name "v4_$($d[1])" --ckpt checkpoints/detector_v4.pt --m4-metrics outputs/m8/metrics.json *>> outputs\m8\centre.log }
& .venv\Scripts\python.exe scripts\v2_compare.py --model v4 --table *> outputs\m8\compare.log
"V4_ALL_DONE" | Out-File outputs\m8\done.txt