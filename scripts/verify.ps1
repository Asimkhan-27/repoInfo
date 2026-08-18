$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw ".venv is missing. Run scripts\setup.ps1 first."
}

Push-Location $projectRoot
try {
    & $venvPython -c "import sys; print(sys.version); raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)"
    if ($LASTEXITCODE -ne 0) { throw ".venv must use Python 3.11." }

    & $venvPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw "Dependency validation failed. Rerun scripts\setup.ps1." }

    if ($null -eq (Get-Command ollama -ErrorAction SilentlyContinue)) {
        throw "Ollama is not installed or is not on PATH. Install Ollama, then retry."
    }
    & ollama --version
    if ($LASTEXITCODE -ne 0) { throw "Ollama could not be started." }

    $model = (& $venvPython -c "from backend.core.config import get_settings; print(get_settings().ollama_model)").Trim()
    $models = & ollama list
    if ($LASTEXITCODE -ne 0) { throw "Could not query installed Ollama models." }
    if (-not ($models | Select-String -SimpleMatch $model -Quiet)) {
        throw "Configured Ollama model '$model' is missing. Run: ollama pull $model"
    }

    & $venvPython -c "from backend.main import app; print(f'Application import: {app.title}')"
    if ($LASTEXITCODE -ne 0) { throw "RepoInfo application import failed." }
}
finally {
    Pop-Location
}

Write-Host "RepoInfo verification completed successfully."
