@echo off
title Green Building Digital Twin - Live Demo
cls
echo ======================================================================
echo           GREEN BUILDING DIGITAL TWIN ^& ENERGY OPTIMIZER
echo              Hackathon Live Demo Environment (OCT 2026)
echo ======================================================================
echo.
echo [1/3] Checking Python environment...
python --version
if errorlevel 1 (
    echo Error: Python is not found in PATH!
    pause
    exit /b 1
)

echo.
echo [2/3] Launching Web Browser at http://localhost:8000 ...
start "" http://localhost:8000

echo.
echo [3/3] Starting Unified Backend Server on port 8000...
echo - Live Camera / YOLO Vision Streaming: Ready
echo - Advanced Thermal Energy Limiter: Ready
echo - Google Gemini GenAI Operations Dispatcher: Ready
echo.
echo Press Ctrl+C in this console window to stop the server.
echo ======================================================================
cd /d "%~dp0"
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
pause
