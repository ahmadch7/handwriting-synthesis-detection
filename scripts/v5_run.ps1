Set-Location C:\Users\Ahmad\Documents\hwsd
& .venv\Scripts\python.exe scripts\train_detector.py --data data\m5_mix --epochs 12 --photo-grey-aug 0.5 --out checkpoints\detector_v5.pt --metrics-out outputs\m9\metrics.json *> outputs\m9\train.log
& .venv\Scripts\python.exe scripts\export_onnx.py checkpoints\detector_v5.pt outputs\onnx\detector_v5.onnx *> outputs\m9\export.log
Copy-Item outputs\m9\metrics.json outputs\onnx\detector_v5.json
& .venv\Scripts\python.exe scripts\grey_eval.py v5 *> outputs\m9\grey_eval.log
"V5_ALL_DONE" | Out-File outputs\m9\done.txt