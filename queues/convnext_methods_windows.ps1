param(
    [string]$Project = 'E:\data\code\cxr-methods-20261203',
    [string]$Python = 'D:\resource\env\miniconda3\envs\cxr\python.exe',
    [string]$Data = 'E:\data\datasets\cxr_methods_20261203',
    [string]$OutputRoot = 'E:\data\outputs\cxr-methods-20261203',
    [string]$AssetRoot = 'E:\data\code\cxr-methods-20261203',
    [switch]$PreflightOnly
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HOME = "$AssetRoot\hf_cache"
$env:OMP_NUM_THREADS = '8'
Set-Location -LiteralPath $Project
New-Item -ItemType Directory -Force $OutputRoot | Out-Null
$log = Join-Path $OutputRoot 'queue.log'
$utf8 = New-Object System.Text.UTF8Encoding($false)
function Write-Log([string]$Line) {
    [System.IO.File]::AppendAllText($log, $Line + [Environment]::NewLine, $utf8)
    Write-Host $Line
}
function Invoke-Logged([string[]]$Arguments, [string]$ExtraLog = '') {
    Write-Log "[$(Get-Date -Format o)] COMMAND $Python $($Arguments | ConvertTo-Json -Compress)"
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $Python @Arguments 2>&1 | ForEach-Object {
        $line = $_.ToString()
        Write-Log $line
        if ($ExtraLog) { [System.IO.File]::AppendAllText($ExtraLog, $line + [Environment]::NewLine, $utf8) }
    }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    Write-Log "[$(Get-Date -Format o)] EXIT=$code"
    return [int]$code
}
$lock = $null
try {
    $lock = [System.IO.File]::Open((Join-Path $OutputRoot 'queue.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    Write-Log "[$(Get-Date -Format o)] START host=$env:COMPUTERNAME cwd=$Project pid=$PID source=$(Get-Content "$Project\source_revision.txt")"
    $solution = Join-Path $Project 'solutions\16_convnext_methods'
    if ((Invoke-Logged @('-u', "$solution\tests\test_methods.py")) -ne 0) { throw 'method tests failed' }
    if ($PreflightOnly) { Write-Log 'PREFLIGHT_ONLY_PASS'; exit 0 }
    while (!(Test-Path "$Data\transfer_complete.txt") -or !(Test-Path "$AssetRoot\weights_ready.json")) {
        Write-Log "[$(Get-Date -Format o)] WAIT original data transfer / pinned pretrained weight"
        Start-Sleep -Seconds 30
    }
    if ((Get-PSDrive E).Free -lt 25GB) { throw 'Less than 25 GiB output disk space' }
    if ((Invoke-Logged @('-u', "$solution\verify_windows_data.py", '--data', $Data, '--out', "$OutputRoot\data_audit.json")) -ne 0) { throw 'data quality gate failed' }
    $names = (Get-Content "$Project\queues\convnext_methods_hosts.json" -Raw | ConvertFrom-Json).windows
    foreach ($name in $names) {
        $config = "$solution\configs\$name.yaml"
        $output = "$OutputRoot\train\16_convnext_methods\$name"
        $run = "$output\$name"
        if ((Test-Path "$run\completed.json") -and (Test-Path "$run\best.pt")) { Write-Log "SKIP completed $name"; continue }
        while (@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'train.py|train_.*\.py' }).Count -gt 0) {
            Write-Log "WAIT another training process before $name"; Start-Sleep -Seconds 30
        }
        if ((Test-Path $run) -and !(Test-Path "$run\last.pt")) {
            $saved = @(Get-ChildItem $run -Filter '*.pt')
            $metrics = Join-Path $run 'metrics.csv'
            if ($saved.Count -gt 0 -or ((Test-Path $metrics) -and (Get-Item $metrics).Length -gt 0)) { throw "Missing last.pt with saved progress: $run; inspect before recovery" }
            $archive = Join-Path $OutputRoot ('interrupted_before_checkpoint\' + $name + '_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
            New-Item -ItemType Directory -Force -Path (Split-Path $archive) | Out-Null
            Move-Item -LiteralPath $run -Destination $archive
            Write-Log "PRESERVED interrupted initial run at $archive; restart epoch 1"
        }
        $batch = 16; $accum = 1
        $common = @('--config', $config, '--train-csv', "$Data\train_manifest.csv", '--valid-csv', "$Data\valid_manifest.csv", '--image-root', $Data, '--workers', '4', '--gpu-memory-limit-gib', '13')
        while ($true) {
            $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
            $smoke = "$OutputRoot\smoke\${name}_b${batch}_$stamp"
            $smokeLog = "$OutputRoot\smoke_${name}_b${batch}_$stamp.log"
            $rc = Invoke-Logged (@('-u', "$solution\train.py") + $common + @('--output', $smoke, '--batch-size', "$batch", '--accumulation-steps', "$accum", '--smoke-steps', '2')) $smokeLog
            if ($rc -eq 0) { break }
            if ((Select-String -LiteralPath $smokeLog -Pattern 'CUDA out of memory|OutOfMemoryError' -Quiet) -and $batch -gt 1) {
                $batch = [int]($batch / 2); $accum = [int](16 / $batch)
                Write-Log "OOM fallback physical_batch=$batch accumulation=$accum effective_batch=16"
            } else { throw "smoke failed $name" }
        }
        $resumeArgs = @()
        if (Test-Path "$run\last.pt") { $resumeArgs = @('--resume', "$run\last.pt"); Write-Log "RESUME $name from last.pt; epoch boundary" }
        else { Write-Log "FRESH $name" }
        Write-Log "TRAIN $name batch=$batch accumulation=$accum effective_batch=16"
        $rc = Invoke-Logged (@('-u', "$solution\train.py") + $common + @('--output', $output, '--batch-size', "$batch", '--accumulation-steps', "$accum") + $resumeArgs)
        if ($rc -ne 0) { throw "training failed $name" }
        if ((Invoke-Logged @('-u', "$solution\collect_results.py", '--root', $OutputRoot)) -ne 0) { throw 'summary failed' }
    }
    Write-Log "[$(Get-Date -Format o)] ALL_DONE QUEUE_EXIT=0"
} catch {
    Write-Log "[$(Get-Date -Format o)] QUEUE_EXIT=1 $($_.Exception.ToString())"
    exit 1
} finally {
    if ($null -ne $lock) { $lock.Dispose() }
}
