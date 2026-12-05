param([Parameter(Mandatory=$true)][string]$ReadyFile)
$ErrorActionPreference = 'Stop'
$procId = $PID
$chain = @()
for ($depth = 0; $depth -lt 20 -and $procId; $depth++) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$procId"
    if (!$process) { break }
    $chain += "$($process.Name):$procId"
    if ($process.Name -match '^pycharm(64)?\.exe$') { break }
    $procId = $process.ParentProcessId
}
if (!($chain -match '^pycharm(64)?\.exe:')) { throw 'Open this queue in a PyCharm terminal.' }
$Project = Split-Path -Parent $PSScriptRoot
$Python = 'D:\resource\env\miniconda3\envs\cxr\python.exe'
$Data = 'E:\data\datasets\cxr_methods_20261203'
$Output = 'E:\data\outputs\cxr-vit-small-loss-20261205'
$env:PYTHONPATH = Join-Path $Project 'deps'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '8'
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$lock = [System.IO.File]::Open((Join-Path $Output 'queue.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
$log = Join-Path $Output 'queue.log'
$rc = 1
try {
    ($chain -join ' -> ') | Set-Content -Encoding ascii -LiteralPath $ReadyFile
    "[$(Get-Date -Format o)] START host=$env:COMPUTERNAME pid=$PID cwd=$Project ancestry=$($chain -join ' -> ')" | Tee-Object -FilePath $log -Append
    $argsList = @('-u', "$PSScriptRoot\preprocess_combinations.py", '--host', 'windows',
        '--train', "$Data\train_manifest.csv", '--val', "$Data\valid_manifest.csv",
        '--image-root', $Data, '--out', $Output, '--weights', "$Project\weights", '--cap', '13', '--loss-trial', 'asl', '--loss-trial', 'weighted_bce')
    "COMMAND $Python $($argsList -join ' ')" | Tee-Object -FilePath $log -Append
    $ErrorActionPreference = 'Continue'
    & $Python @argsList 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $rc = $LASTEXITCODE
} finally {
    "[$(Get-Date -Format o)] QUEUE_EXIT=$rc" | Tee-Object -FilePath $log -Append
    $lock.Dispose()
}
exit $rc
