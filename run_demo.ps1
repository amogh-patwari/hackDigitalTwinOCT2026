# Green Building Digital Twin - PowerShell Launcher
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "          GREEN BUILDING DIGITAL TWIN & ENERGY OPTIMIZER" -ForegroundColor Green
Write-Host "             Hackathon Live Demo Environment (OCT 2026)" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "`n[1/3] Python environment check:" -ForegroundColor Yellow
python --version

Write-Host "`n[2/3] Launching Web Browser at http://localhost:8000 ..." -ForegroundColor Yellow
Start-Process "http://localhost:8000"

Write-Host "`n[3/3] Starting Unified Backend Server on port 8000..." -ForegroundColor Yellow
Write-Host "- Real-Time Camera YOLO Vision: Active" -ForegroundColor Gray
Write-Host "- Dynamic Thermal & Demand Limiter: Active" -ForegroundColor Gray
Write-Host "- Gemini 3.8 Flash Operations Dispatch: Active" -ForegroundColor Gray
Write-Host "`nServer running. Press Ctrl+C to stop.`n" -ForegroundColor Cyan

python -m uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
