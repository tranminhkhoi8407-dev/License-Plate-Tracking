$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Virtual environment not found. Run .\setup_windows.ps1 first."
}

& ".venv\Scripts\python.exe" -m streamlit run streamlit_app.py

