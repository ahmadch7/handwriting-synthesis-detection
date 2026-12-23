# V7: V6 data + real phone photos of pen writing (scripts/v7_build.py), judged by V6's two rules.
# About 45 min on the RTX 2060. Log: outputs\m11\run.log
Set-Location C:\Users\Ahmad\Documents\hwsd
New-Item -ItemType Directory -Force outputs\m11, outputs\onnx | Out-Null
$py = ".venv\Scripts\python.exe"
function Step($name, [scriptblock]$cmd) {
    "[$(Get-Date -Format HH:mm:ss)] $name" | Out-File -Append outputs\m11\run.log
    & $cmd *>> outputs\m11\run.log
    if ($LASTEXITCODE -ne 0) { "FAILED: $name (exit $LASTEXITCODE)" | Out-File -Append outputs\m11\run.log; exit 1 }
}
Step "build data\v7"       { & $py scripts\v7_build.py }
Step "shortcut audit"      { & $py scripts\shortcut_check.py --data data\v7 --eval-split val }
Step "train V7"            { & $py scripts\train_detector.py --data data\v7 --epochs 12 --photo-grey-aug 0.5 --out checkpoints\detector_v7.pt --metrics-out outputs\m11\metrics.json }
Step "export ONNX"         { & $py scripts\export_onnx.py checkpoints\detector_v7.pt outputs\onnx\detector_v7.onnx }
Copy-Item outputs\m11\metrics.json outputs\onnx\detector_v7.json
Step "grey eval v7"        { & $py scripts\grey_eval.py v7 }
Step "line rule"           { & $py scripts\v6_gate.py v7 }
Step "page rule"           { & $py scripts\grey_page_rule.py v7 }
"V7_ALL_DONE $(Get-Date -Format s)" | Out-File outputs\m11\done.txt
