# V6: train on real photos of the printed kit, then judge it with the pre-set rule.
# Put photos in data\v6_photos\<phone name>\ (see outputs\v6_kit\PHOTO_GUIDE.md), then:
#   powershell -ExecutionPolicy Bypass -File scripts\v6_run.ps1
# About 1.5-2.5 h on the RTX 2060 (most of it is scoring ~15,000 real lines twice). Log: outputs\m10\run.log
Set-Location C:\Users\Ahmad\Documents\hwsd
New-Item -ItemType Directory -Force outputs\m10, outputs\onnx | Out-Null
$py = ".venv\Scripts\python.exe"
function Step($name, [scriptblock]$cmd) {
    "[$(Get-Date -Format HH:mm:ss)] $name" | Out-File -Append outputs\m10\run.log
    & $cmd *>> outputs\m10\run.log
    if ($LASTEXITCODE -ne 0) { "FAILED: $name (exit $LASTEXITCODE)" | Out-File -Append outputs\m10\run.log; exit 1 }
}
Step "ingest photos"       { & $py scripts\v6_ingest.py data\v6_photos }
Step "build data\v6"       { & $py scripts\v6_build.py --dup 4 }
Step "shortcut audit, photos only (want AUC near 0.5)" { & $py scripts\shortcut_check.py --data data\v6_photo --eval-split test }
Step "shortcut audit, full V6 data" { & $py scripts\shortcut_check.py --data data\v6 --eval-split val }
Step "train V6"            { & $py scripts\train_detector.py --data data\v6 --epochs 12 --out checkpoints\detector_v6.pt --metrics-out outputs\m10\metrics.json }
Step "export ONNX"         { & $py scripts\export_onnx.py checkpoints\detector_v6.pt outputs\onnx\detector_v6.onnx }
Copy-Item outputs\m10\metrics.json outputs\onnx\detector_v6.json
Step "grey eval v1 + v6"   { & $py scripts\grey_eval.py v1 v6 }
Step "gate (rule fixed Dec 22)" { & $py scripts\v6_gate.py }
"V6_ALL_DONE $(Get-Date -Format s)" | Out-File outputs\m10\done.txt
