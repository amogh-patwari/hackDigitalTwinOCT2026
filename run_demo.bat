@echo off
title Green Building Digital Twin - Unified Streamlit Pipeline
cls
echo ======================================================================
echo           GREEN BUILDING DIGITAL TWIN & ENERGY OPTIMIZER
echo         End-to-End Pipeline: CV -> Digital Twin -> GenAI
echo ======================================================================
echo.
echo [1/2] Checking Python environment...
python --version
if errorlevel 1 (
    echo Error: Python is not found in PATH!
    pause
    exit /b 1
)

echo.
echo [2/2] Launching Unified Streamlit Application...
echo - Tab 1: Live CV Occupancy & Room Ingestion (YOLOv8)
echo - Tab 2: 3D Digital Twin & Energy Simulation
echo - Tab 3: GenAI Advisory & SCADA Optimization
echo.
echo Access URL: http://localhost:8501
echo ======================================================================
cd /d "%~dp0"
streamlit run "digital twin/app.py"
pause
