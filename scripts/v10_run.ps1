# V10: build -> audit -> train -> export -> score and judge. Log: outputs\v10\run.log
Set-Location C:\Users\Ahmad\Documents\hwsd
$env:PYTHONUTF8 = "1"
Add-Type 'using System;using System.Runtime.InteropServices;public class Awake{[DllImport("kernel32.dll")]public static extern uint SetThreadExecutionState(uint f);}'
[void][Awake]::SetThreadExecutionState([uint32]"0x80000001")   # no sleep while this window runs
New-Item -ItemType Directory -Force outputs\v10, outputs\onnx | Out-Null
Remove-Item outputs\v10\done.txt -ErrorAction SilentlyContinue
$py = ".venv\Scripts\python.exe"
function Step($name, [scriptblock]$cmd) {
    "[$(Get-Date -Format HH:mm:ss)] $name" | Out-File -Append outputs\v10\run.log
    & $cmd *>> outputs\v10\run.log
    if ($LASTEXITCODE -ne 0) { "FAILED: $name (exit $LASTEXITCODE)" | Out-File -Append outputs\v10\run.log; exit 1 }
}
Step "build data\v10"      { & $py -u scripts\v10_build.py }
Step "shortcut audit"      { & $py scripts\shortcut_check.py --data data\v10 --eval-split val --normalize --max-auc 0.80 }
Step "train V10"           { & $py -u scripts\train_detector.py --data data\v10 --epochs 12 --photo-grey-aug 0.3 --res-aug 0.3 --out checkpoints\detector_v10.pt --metrics-out outputs\v10\metrics.json }
Step "export ONNX"         { & $py scripts\export_onnx.py checkpoints\detector_v10.pt outputs\onnx\detector_v10.onnx }
Copy-Item outputs\v10\metrics.json outputs\onnx\detector_v10.json
Step "score and judge"     { & $py -u scripts\v10_eval.py }
"V10_ALL_DONE $(Get-Date -Format s)" | Out-File outputs\v10\done.txt
