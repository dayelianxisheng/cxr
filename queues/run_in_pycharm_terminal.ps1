param([string]$Project='E:\data\code\cxr-team',[string]$ReadyFile='')
$ErrorActionPreference='Stop'
# Refuse to train unless an ancestor is the IDE (including its terminal helper).
$idNow=$PID;$inside=$false;$chain=@()
for($i=0;$i -lt 15 -and $idNow -gt 0;$i++){
 $p=Get-CimInstance Win32_Process -Filter "ProcessId=$idNow"
 if(!$p){break};$chain+=($p.Name+':'+$p.ProcessId)
 if($p.Name -match '^pycharm(64)?\.exe$'){$inside=$true;break}
 $idNow=$p.ParentProcessId
}
if(!$inside){throw ('Run this script in the PyCharm Terminal, not an external PowerShell. Ancestors: '+($chain -join ' -> '))}
if($ReadyFile){Set-Content -LiteralPath $ReadyFile -Value ($chain -join ' -> ') -Encoding UTF8}
$logRoot='E:\data\outputs\cxr-ide-queue'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
Start-Transcript -Path (Join-Path $logRoot ('queue_'+(Get-Date -Format yyyyMMdd_HHmmss)+'.log'))
Write-Host ('Verified IDE ancestors: '+($chain -join ' -> '))
Set-Location -LiteralPath $Project
# Preserve any existing Tiny queue; wait for its entire process, including epoch gaps.
while(@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match 'powershell' -and $_.CommandLine -match '[\\/]convnext_tiny_windows.ps1'}).Count -gt 0){
 Write-Host "[$(Get-Date -Format o)] Waiting for active Tiny queue";Start-Sleep 30
}
# Each queue runs in its own PowerShell process, so a skip-only run
# still supplies a fresh exit status to the orchestrator.
try {
    foreach ($queue in 'convnext_tiny_windows.ps1', 'pad_backbones_windows.ps1') {
        $script = Join-Path (Join-Path $Project 'queues') $queue
        & "$PSHOME\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File $script -Project $Project
        $code = $LASTEXITCODE
        Write-Host "[$(Get-Date -Format o)] $queue exited with code $code"
        if ($code -ne 0) { throw "$queue failed with exit code $code; inspect queue.log" }
    }
} finally {
    Stop-Transcript
}
