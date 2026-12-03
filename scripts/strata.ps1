# Strata control from PowerShell: .\scripts\strata.ps1 status | install | plan | download | deploy | bench | stop | kilo
# Thin wrapper over `python -m localdeploy.strata` using LocalDeploy's own virtual environment. See docs/STRATA.md.
$projectDir = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectDir '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "LocalDeploy's Python environment is missing: $python (run scripts\start.ps1 once)." }
Push-Location -LiteralPath $projectDir
try { & $python -m localdeploy.strata @args; exit $LASTEXITCODE } finally { Pop-Location }
