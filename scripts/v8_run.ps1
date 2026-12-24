# V8: build -> audit -> train -> export -> score and judge. Log: outputs\m12\run.log
Set-Location C:\Users\Ahmad\Documents\hwsd
$env:PYTHONUTF8 = "1"
Add-Type 'using System;using System.Runtime.InteropServices;public class Awake{[DllImport("kernel32.dll")]public static extern uint SetThreadExecutionState(uint f);}'
[void][Awake]::SetThreadExecutionState([uint32]"0x80000001")   # no sleep while this window runs
New-Item -ItemType Directory -Force outputs\m12, outputs\onnx | Out-Null
Remove-Item outputs\m12\done.txt -ErrorAction SilentlyContinue
$py = ".venv\Scripts\python.exe"
function Step($name, [scriptblock]$cmd) {
    "[$(Get-Date -Format HH:mm:ss)] $name" | Out-File -Append outputs\m12\run.log
    & $cmd *>> outputs\m12\run.log
    if ($LASTEXITCODE -ne 0) { "FAILED: $name (exit $LASTEXITCODE)" | Out-File -Append outputs\m12\run.log; exit 1 }
}
Step "build data\v8"       { & $py -u scripts\v8_build.py }
Step "shortcut audit"      { & $py scripts\shortcut_check.py --data data\v8 --eval-split val --normalize }
Step "train V8"            { & $py -u scripts\train_detector.py --data data\v8 --epochs 12 --photo-grey-aug 0.3 --res-aug 0.3 --out checkpoints\detector_v8.pt --metrics-out outputs\m12\metrics.json }
Step "export ONNX"         { & $py scripts\export_onnx.py checkpoints\detector_v8.pt outputs\onnx\detector_v8.onnx }
Copy-Item outputs\m12\metrics.json outputs\onnx\detector_v8.json
Step "score and judge"     { & $py -u scripts\v8_eval.py }
"V8_ALL_DONE $(Get-Date -Format s)" | Out-File outputs\m12\done.txt
