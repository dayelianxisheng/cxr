param(
    [string]$Project = 'E:\data\code\cxr-team',
    [string]$IDE = 'D:\software\Professional\PyCharm 2025.1.3.1\bin\pycharm64.exe'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $Project
if (!(Test-Path "$Project\.git")) { throw 'Expected a Git clone, not a copied source tree' }
if (!(Test-Path $IDE)) { throw "IDE not found: $IDE" }
$Host.UI.RawUI.WindowTitle = 'CXR Windows - 13 experiments - keep this window open'
& git rev-parse HEAD | Set-Content -Encoding ascii "$Project\source_revision.txt"
if ($LASTEXITCODE -ne 0) { throw 'Unable to record source revision' }
Start-Process -FilePath $IDE -ArgumentList @("`"$Project`"") -WorkingDirectory $Project
Write-Host 'PyCharm project opened. This PowerShell window owns the serial training queue.'
Write-Host 'Keep this window and Windows awake. Data transfer must finish before training.'
& "$Project\queues\convnext_methods_windows.ps1" -Project $Project
