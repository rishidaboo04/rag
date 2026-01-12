# =============================================================================
# RAG Demo Application Setup Script (Windows PowerShell)
# =============================================================================
# This script will:
#   1. Create a Python virtual environment
#   2. Activate it
#   3. Install all required dependencies
#   4. Optionally run the application
#
# Usage:
#   .\setup.ps1           # Setup only
#   .\setup.ps1 -Run      # Setup and run the application
#
# Note: You may need to run this first to allow script execution:
#   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
# =============================================================================

param(
    [switch]$Run
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "   RAG Demo Application Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Python is installed
Write-Host "[1/4] Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "      Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "ERROR: Python is not installed or not in PATH." -ForegroundColor Red
    Write-Host "Please install Python 3.9+ from https://python.org" -ForegroundColor Red
    exit 1
}

# Create virtual environment if it doesn't exist
Write-Host "[2/4] Setting up virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "      Virtual environment already exists" -ForegroundColor Green
} else {
    Write-Host "      Creating virtual environment..."
    python -m venv venv
    Write-Host "      Virtual environment created" -ForegroundColor Green
}

# Activate virtual environment
Write-Host "[3/4] Activating virtual environment..." -ForegroundColor Yellow
$activateScript = ".\venv\Scripts\Activate.ps1"
if (Test-Path $activateScript) {
    . $activateScript
    Write-Host "      Virtual environment activated" -ForegroundColor Green
} else {
    Write-Host "ERROR: Could not find activation script at $activateScript" -ForegroundColor Red
    exit 1
}

# Install dependencies
Write-Host "[4/4] Installing dependencies..." -ForegroundColor Yellow
Write-Host "      This may take a few minutes on first run..."
pip install --upgrade pip | Out-Null
pip install -r requirements.txt
Write-Host "      Dependencies installed" -ForegroundColor Green

# Check for .env file
Write-Host ""
if (!(Test-Path ".env")) {
    Write-Host "========================================" -ForegroundColor Yellow
    Write-Host "   IMPORTANT: .env file not found" -ForegroundColor Yellow
    Write-Host "========================================" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Create a .env file with your API key:" -ForegroundColor White
    Write-Host "  GROQ_API_KEY=your-groq-api-key-here" -ForegroundColor Gray
    Write-Host ""
    Write-Host "Without this, the system will use a mock generator." -ForegroundColor Gray
    Write-Host ""
} else {
    Write-Host "Found .env file" -ForegroundColor Green
}

Write-Host "========================================" -ForegroundColor Green
Write-Host "   Setup Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""

if ($Run) {
    Write-Host "Starting the application..." -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Access the app at: http://localhost:8000" -ForegroundColor White
    Write-Host "API docs at:       http://localhost:8000/docs" -ForegroundColor White
    Write-Host ""
    Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Gray
    Write-Host ""
    python app.py
} else {
    Write-Host "To run the application:" -ForegroundColor White
    Write-Host ""
    Write-Host "  Option 1 - Activate venv and run manually:" -ForegroundColor Gray
    Write-Host "    .\venv\Scripts\Activate.ps1" -ForegroundColor Cyan
    Write-Host "    python app.py" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "  Option 2 - Run this script with -Run flag:" -ForegroundColor Gray
    Write-Host "    .\setup.ps1 -Run" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "  Option 3 - Use the run script directly:" -ForegroundColor Gray
    Write-Host "    .\run.ps1" -ForegroundColor Cyan
    Write-Host ""
}
