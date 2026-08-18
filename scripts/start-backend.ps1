$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw ".venv is missing. Run scripts\setup.ps1 first."
}

Push-Location $projectRoot
try {
    $values = & $venvPython -c "from backend.core.config import get_settings; s=get_settings(); print(s.api_host); print(s.api_port)"
    if ($LASTEXITCODE -ne 0) { throw "Could not read backend configuration." }
    Write-Host "Starting RepoInfo backend at http://$($values[0]):$($values[1])"
    & $venvPython -m uvicorn backend.main:app --host $values[0] --port $values[1]
}
finally {
    Pop-Location
}
