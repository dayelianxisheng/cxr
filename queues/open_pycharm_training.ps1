param([string]$Project='E:\data\code\cxr-team',[string]$IDE='D:\software\Professional\PyCharm 2025.1.3.1\bin\pycharm64.exe',[switch]$CheckOnly)
$ErrorActionPreference='Stop'
foreach($p in @($IDE,"$Project\queues\run_in_pycharm_terminal.ps1","$Project\queues\convnext_tiny_windows.ps1","$Project\queues\pad_backbones_windows.ps1")){if(!(Test-Path -LiteralPath $p)){throw "Missing $p"}}
if($CheckOnly){Write-Host 'Launcher paths OK';exit 0}
if([System.Diagnostics.Process]::GetCurrentProcess().SessionId -eq 0){throw 'Run this launcher from the Windows desktop, not SSH/session 0.'}
$running=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match 'powershell' -and $_.CommandLine -match '[\\/]run_in_pycharm_terminal.ps1'})
if($running.Count){Write-Host 'IDE queue already exists';exit 0}
Stop-ScheduledTask -TaskName CXR_Pad_Backbones_20261204 -ErrorAction SilentlyContinue
Disable-ScheduledTask -TaskName CXR_Pad_Backbones_20261204 -ErrorAction SilentlyContinue | Out-Null
Start-Process -FilePath $IDE -ArgumentList "`"$Project`""
$ws=New-Object -ComObject WScript.Shell
$ideProcess=$null
for($i=0;$i -lt 30;$i++){
 $ideProcess=Get-Process pycharm64 -ErrorAction SilentlyContinue | Where-Object {$_.MainWindowTitle -like '*cxr-team*'} | Select-Object -First 1
 if($ideProcess -and $ws.AppActivate($ideProcess.Id)){break};Start-Sleep 1
}
if(!$ideProcess -or !$ws.AppActivate($ideProcess.Id)){throw 'Cannot focus cxr-team PyCharm project. Open the project and retry.'}
# Default JetBrains Windows keymap: editor focus, terminal focus, then a NEW tab.
$ws.SendKeys('{ESC}');Start-Sleep -Milliseconds 300
$ws.SendKeys('%{F12}');Start-Sleep 1
$ws.SendKeys('^+t');Start-Sleep 3
if(!$ws.AppActivate($ideProcess.Id)){throw 'Lost PyCharm focus'}
$ready=Join-Path $env:TEMP ('cxr_ide_ready_'+[guid]::NewGuid().ToString('N')+'.txt')
$command="powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$Project\queues\run_in_pycharm_terminal.ps1`" -ReadyFile `"$ready`""
# Escape SendKeys metacharacters; send only into newly created terminal tab.
foreach($ch in $command.ToCharArray()){
 $v=[string]$ch
 if('+^%~()[]{}'.Contains($v)){$v='{'+$v+'}'}
 $ws.SendKeys($v)
}
$ws.SendKeys('{ENTER}')
for($i=0;$i -lt 20;$i++){if(Test-Path -LiteralPath $ready){Write-Host 'Verified: queue is owned by PyCharm terminal';Get-Content $ready;exit 0};Start-Sleep 1}
throw 'IDE terminal handoff not confirmed. Do not repeat blindly. Open Alt+F12 and run queues\run_in_pycharm_terminal.ps1 there.'
