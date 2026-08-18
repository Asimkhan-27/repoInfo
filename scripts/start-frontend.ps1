$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw ".venv is missing. Run scripts\setup.ps1 first."
}

Push-Location $projectRoot
try {
    $values = & $venvPython -c "from backend.core.config import get_settings; s=get_settings(); print(s.frontend_host); print(s.frontend_port)"
    if ($LASTEXITCODE -ne 0) { throw "Could not read frontend configuration." }
    Write-Host "Starting RepoInfo frontend at http://$($values[0]):$($values[1])"
    & $venvPython -m streamlit run frontend\app.py `
        --server.address $values[0] `
        --server.port $values[1]
}
finally {
    Pop-Location
}
