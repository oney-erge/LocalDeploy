# LocalDeploy from the terminal: .\scripts\ld.ps1 status | recommend coding | pick coding | run local/coder "hi" ...
$root = Split-Path -Parent $PSScriptRoot
& (Join-Path $root ".venv\Scripts\python.exe") -m localdeploy @args
exit $LASTEXITCODE
