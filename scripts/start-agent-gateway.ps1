# Start the local agent gateway without opening a browser or killing a process.
$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $projectDir '.env'
$port = 8000
if (Test-Path -LiteralPath $envFile) {
    foreach ($line in Get-Content -LiteralPath $envFile) {
        if ($line -match '^\s*API_PORT\s*=\s*["'']?(\d+)["'']?\s*$') {
            $port = [int]$Matches[1]
        }
    }
}

# Multiple VS Code windows and the Windows Startup shortcut can run together.
$mutex = [Threading.Mutex]::new($false, 'Local\LocalDeployAgentGateway')
$locked = $false
try {
    try { $locked = $mutex.WaitOne(30000) }
    catch [Threading.AbandonedMutexException] { $locked = $true }
    if (-not $locked) { throw 'Timed out waiting for another gateway startup.' }

    $ollama = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (-not (Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue)) {
        if (-not (Test-Path -LiteralPath $ollama)) { throw "Ollama not found: $ollama" }
        Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
    }

    $healthUrl = "http://127.0.0.1:$port/health"
    if (-not (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)) {
        $python = Join-Path $projectDir '.venv\Scripts\python.exe'
        if (-not (Test-Path -LiteralPath $python)) { throw "LocalDeploy's Python environment is missing: $python" }
        $logs = Join-Path $projectDir 'logs'
        New-Item -ItemType Directory -Path $logs -Force | Out-Null
        Start-Process -FilePath $python -ArgumentList 'api_server.py' -WorkingDirectory $projectDir `
            -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logs 'agent-gateway.out.log') `
            -RedirectStandardError (Join-Path $logs 'agent-gateway.err.log') | Out-Null
    }

    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        try {
            $health = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
            if ($health.server -eq 'ok' -and $null -ne $health.ollama) {
                if (-not $health.ollama.reachable) { throw 'LocalDeploy is running, but Ollama is not reachable.' }
                Write-Output "LocalDeploy and Ollama are ready at $healthUrl"
                return
            }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
    throw "LocalDeploy or Ollama did not become ready at $healthUrl. Check logs/agent-gateway.err.log and port $port."
}
finally {
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
