$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    try {
        $version = & py -3.11 --version 2>&1
    }
    catch {
        throw "Python 3.11 is required. Install 64-bit Python 3.11, then rerun this script."
    }
    if ($LASTEXITCODE -ne 0 -or $version -notmatch "Python 3\.11\.") {
        throw "Python 3.11 is required. The Python launcher could not find it."
    }
    Write-Host "Creating the project-local Python 3.11 environment..."
    & py -3.11 -m venv (Join-Path $projectRoot ".venv")
    if ($LASTEXITCODE -ne 0) { throw "Could not create .venv with Python 3.11." }
}

& $venvPython -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) {
    throw ".venv is not using Python 3.11. Remove only .venv and rerun setup.ps1."
}

$runtime = Get-ItemProperty `
    -LiteralPath "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64" `
    -ErrorAction SilentlyContinue
if ($null -eq $runtime -or $runtime.Installed -ne 1) {
    throw "Microsoft Visual C++ 2015-2022 Redistributable (x64) is required. Install it from Microsoft, then rerun setup.ps1."
}

Push-Location $projectRoot
try {
    Write-Host "Updating pip inside .venv..."
    & $venvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

    Write-Host "Installing CPU-only PyTorch from the official PyTorch wheel index..."
    & $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "CPU-only PyTorch installation failed." }

    Write-Host "Installing RepoInfo and development dependencies into .venv..."
    & $venvPython -m pip install -e ".[dev]"
    if ($LASTEXITCODE -ne 0) { throw "RepoInfo dependency installation failed." }
}
finally {
    Pop-Location
}

Write-Host "Setup complete. Ollama models are not downloaded automatically."
Write-Host "If needed, run: ollama pull qwen2.5-coder:7b"
