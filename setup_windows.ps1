$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating Python 3.11 virtual environment..."
    py -3.11 -m venv .venv
}

Write-Host "Upgrading pip..."
& ".venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel

Write-Host "Installing project dependencies..."
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt

Write-Host ""
Write-Host "Setup complete. Run: .\start_web.ps1"

