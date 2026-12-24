# V9: fetch -> generate -> build -> audit -> train -> export -> score and judge. Log: outputs\m13\run.log
Set-Location C:\Users\Ahmad\Documents\hwsd
$env:PYTHONUTF8 = "1"
Add-Type 'using System;using System.Runtime.InteropServices;public class Awake{[DllImport("kernel32.dll")]public static extern uint SetThreadExecutionState(uint f);}'
[void][Awake]::SetThreadExecutionState([uint32]"0x80000001")   # no sleep while this window runs
New-Item -ItemType Directory -Force outputs\m13, outputs\onnx | Out-Null
Remove-Item outputs\m13\done.txt -ErrorAction SilentlyContinue
$py = ".venv\Scripts\python.exe"
function Step($name, [scriptblock]$cmd) {
    "[$(Get-Date -Format HH:mm:ss)] $name" | Out-File -Append outputs\m13\run.log
    & $cmd *>> outputs\m13\run.log
    if ($LASTEXITCODE -ne 0) { "FAILED: $name (exit $LASTEXITCODE)" | Out-File -Append outputs\m13\run.log; exit 1 }
}
Step "web photos (rest)"    { & $py -u scripts\v8_fetch.py imgur_rest }
Step "web photos (val)"     { & $py -u scripts\v8_fetch.py imgur_val }
Step "lab records 2"        { & $py -u scripts\v8_fetch.py students2 }
Step "DiffBrush train"      { & $py -u scripts\diffbrush_driver.py --split train --count 1600 }
Step "DiffBrush val"        { & $py -u scripts\diffbrush_driver.py --split val --count 160 }
Step "DiffBrush test"       { & $py -u scripts\diffbrush_driver.py --split test --count 420 }
Step "Emuru test"           { & $py -u scripts\emuru_driver.py --count 420 }
Step "build data\v9"       { & $py -u scripts\v9_build.py }
Step "shortcut audit"      { & $py scripts\shortcut_check.py --data data\v9 --eval-split val --normalize }
Step "train V9"            { & $py -u scripts\train_detector.py --data data\v9 --epochs 12 --photo-grey-aug 0.3 --res-aug 0.3 --out checkpoints\detector_v9.pt --metrics-out outputs\m13\metrics.json }
Step "export ONNX"         { & $py scripts\export_onnx.py checkpoints\detector_v9.pt outputs\onnx\detector_v9.onnx }
Copy-Item outputs\m13\metrics.json outputs\onnx\detector_v9.json
Step "score and judge"     { & $py -u scripts\v9_eval.py }
"V9_ALL_DONE $(Get-Date -Format s)" | Out-File outputs\m13\done.txt
