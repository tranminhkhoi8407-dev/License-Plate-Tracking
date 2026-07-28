@echo off
setlocal

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run setup_windows.ps1 first.
    exit /b 1
)

".venv\Scripts\python.exe" -B -m streamlit run streamlit_app.py

endlocal
