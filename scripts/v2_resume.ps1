Set-Location C:\Users\Ahmad\Documents\hwsd
$log = "outputs\v2\resume.log"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -FilePath $log -Append -Encoding utf8 }
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]2147483649) | Out-Null
$py = ".venv\Scripts\python.exe"
Log "START 4 train V2"
& $py scripts\train_detector.py --data data\v2 --epochs 12 --out checkpoints\detector_v2.pt --metrics-out outputs\v2\metrics.json *>> $log
Log "END 4 train V2 (exit $LASTEXITCODE)"
if (Test-Path checkpoints\detector_v2.pt) {
  Log "START 5 compare V2"
  & $py scripts\v2_compare.py --model v2 --table *>> $log
  Log "END 5 compare V2 (exit $LASTEXITCODE)"
}
Log "RESUME_DONE"
[W.P]::SetThreadExecutionState([uint32]2147483648) | Out-Null
