$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Önce scripts/setup.ps1 ile ortamı kurun.' }
& $projectPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Testler başarısız.' }
$runName = 'runs/demo-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $projectPython -m pmhcf demo --out $runName
if ($LASTEXITCODE -ne 0) { throw 'Demo tamamlanamadı.' }
Write-Output "Demo çıktıları: $runName"
