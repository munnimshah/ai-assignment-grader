@echo off
title AI Assignment Grading System - Teacher Dashboard
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] First-time setup: Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment. Make sure Python 3.10+ is installed and added to PATH.
        pause
        exit /b 1
    )
    echo [2/2] Installing required packages from requirements.txt...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Package installation encountered an error.
        pause
        exit /b 1
    )
)

echo Opening AI Assignment Grader - Teacher Dashboard...
".venv\Scripts\python.exe" -m streamlit run "app\dashboard.py"
pause
