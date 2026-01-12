# =============================================================================
# RAG Demo Application Run Script (Windows PowerShell)
# =============================================================================
# Quick script to activate venv and run the application.
# Assumes setup.ps1 has already been run.
# =============================================================================

$ErrorActionPreference = "Stop"

# Check if venv exists
if (!(Test-Path "venv")) {
    Write-Host "Virtual environment not found. Run setup.ps1 first." -ForegroundColor Red
    exit 1
}

# Activate virtual environment
$activateScript = ".\venv\Scripts\Activate.ps1"
. $activateScript

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "   Starting RAG Demo Application" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Access the app at: http://localhost:8000" -ForegroundColor White
Write-Host "API docs at:       http://localhost:8000/docs" -ForegroundColor White
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Gray
Write-Host ""

python app.py
