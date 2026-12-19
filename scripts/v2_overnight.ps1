# V2 overnight run. Started by Windows Task Scheduler "HWSD V2 run" at 07:30 (wakes the PC).
# Stages, each logged to outputs\v2\overnight.log; a failed stage is logged and the next
# stage that can still run does. Nothing is committed or pushed.
#   1. V1 on every test set (new real data: GNHK test, CVL, IMGUR5K, friends)  ~40 min
#   2. One-DM fakes in the new writers' styles, until 10:50                  ~2.5 h
#   3. Build data/v2 + shortcut check                                        ~3 min
#   4. Train V2 (12 epochs, same recipe as V1)                                ~10 min
#   5. V2 on every test set + V1-vs-V2 table (outputs\v2\compare.md)          ~40 min
#   6. Put the PC back to sleep
Set-Location C:\Users\Ahmad\Documents\hwsd
New-Item -ItemType Directory -Force outputs\v2 | Out-Null
$log = "outputs\v2\overnight.log"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -FilePath $log -Append -Encoding utf8 }
# Keep the PC awake while this script runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED).
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]2147483649) | Out-Null
$py = ".venv\Scripts\python.exe"
function Stage($name, $argsList) {
    Log "START $name"
    & $py @argsList *>> $log
    Log "END $name (exit $LASTEXITCODE)"
    return $LASTEXITCODE
}
Log "=== HWSD V2 run start ==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader *>> $log
Stage "1 compare V1" @("scripts\v2_compare.py", "--model", "v1") | Out-Null
Stage "2 generate fakes" @("scripts\v2_gen_fakes.py", "--deadline", "10:50") | Out-Null
$b = Stage "3 build data/v2" @("scripts\v2_build.py")
Stage "3b shortcut check" @("scripts\shortcut_check.py", "--data", "data\v2", "--normalize") | Out-Null
if ($b -eq 0) {
    $t = Stage "4 train V2" @("scripts\train_detector.py", "--data", "data\v2", "--epochs", "12", "--out", "checkpoints\detector_v2.pt", "--metrics-out", "outputs\v2\metrics.json")
    if ($t -eq 0 -and (Test-Path checkpoints\detector_v2.pt)) {
        Stage "5 compare V2" @("scripts\v2_compare.py", "--model", "v2", "--table") | Out-Null
    } else { Log "V2 training failed; skipping V2 compare"; Stage "5 table V1 only" @("scripts\v2_compare.py", "--table") | Out-Null }
}
Log "=== HWSD V2 run done ==="
[W.P]::SetThreadExecutionState([uint32]2147483648) | Out-Null
Start-Sleep 60
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::SetSuspendState([System.Windows.Forms.PowerState]::Suspend, $false, $false) | Out-Null
