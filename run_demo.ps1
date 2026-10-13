# Green Building Digital Twin - PowerShell Launcher
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "          GREEN BUILDING DIGITAL TWIN & ENERGY OPTIMIZER" -ForegroundColor Green
Write-Host "         End-to-End Pipeline: CV -> Digital Twin -> GenAI" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "`n[1/2] Checking Python environment:" -ForegroundColor Yellow
python --version

Write-Host "`n[2/2] Launching Unified Streamlit Application at http://localhost:8501 ..." -ForegroundColor Yellow
Write-Host "- Tab 1: Live CV Occupancy & Room Ingestion (YOLOv8)" -ForegroundColor Gray
Write-Host "- Tab 2: 3D Digital Twin & Energy Simulation" -ForegroundColor Gray
Write-Host "- Tab 3: GenAI Advisory & SCADA Optimization" -ForegroundColor Gray
Write-Host "`nApplication running under ONE unified URL. Press Ctrl+C to stop.`n" -ForegroundColor Cyan

streamlit run "digital twin/app.py"
