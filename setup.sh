#!/bin/bash
# =============================================================================
# RAG Demo Application Setup Script (Linux/Mac)
# =============================================================================
# This script will:
#   1. Create a Python virtual environment
#   2. Activate it
#   3. Install all required dependencies
#   4. Optionally run the application
#
# Usage:
#   chmod +x setup.sh      # Make executable (only needed once)
#   ./setup.sh             # Setup only
#   ./setup.sh --run       # Setup and run the application
# =============================================================================

set -e

RUN_APP=false
if [[ "$1" == "--run" ]]; then
    RUN_APP=true
fi

echo ""
echo "========================================"
echo "   RAG Demo Application Setup"
echo "========================================"
echo ""

# Check if Python is installed
echo "[1/4] Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
    PIP_CMD="pip3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
    PIP_CMD="pip"
else
    echo "ERROR: Python is not installed or not in PATH."
    echo "Please install Python 3.9+ from https://python.org"
    exit 1
fi
echo "      Found: $($PYTHON_CMD --version)"

# Create virtual environment if it doesn't exist
echo "[2/4] Setting up virtual environment..."
if [ -d "venv" ]; then
    echo "      Virtual environment already exists"
else
    echo "      Creating virtual environment..."
    $PYTHON_CMD -m venv venv
    echo "      Virtual environment created"
fi

# Activate virtual environment
echo "[3/4] Activating virtual environment..."
source venv/bin/activate
echo "      Virtual environment activated"

# Install dependencies
echo "[4/4] Installing dependencies..."
echo "      This may take a few minutes on first run..."
pip install --upgrade pip > /dev/null 2>&1
pip install -r requirements.txt
echo "      Dependencies installed"

# Check for .env file
echo ""
if [ ! -f ".env" ]; then
    echo "========================================"
    echo "   IMPORTANT: .env file not found"
    echo "========================================"
    echo ""
    echo "Create a .env file with your API key:"
    echo "  GROQ_API_KEY=your-groq-api-key-here"
    echo ""
    echo "Without this, the system will use a mock generator."
    echo ""
else
    echo "Found .env file"
fi

echo "========================================"
echo "   Setup Complete!"
echo "========================================"
echo ""

if [ "$RUN_APP" = true ]; then
    echo "Starting the application..."
    echo ""
    echo "Access the app at: http://localhost:8000"
    echo "API docs at:       http://localhost:8000/docs"
    echo ""
    echo "Press Ctrl+C to stop the server"
    echo ""
    python app.py
else
    echo "To run the application:"
    echo ""
    echo "  Option 1 - Activate venv and run manually:"
    echo "    source venv/bin/activate"
    echo "    python app.py"
    echo ""
    echo "  Option 2 - Run this script with --run flag:"
    echo "    ./setup.sh --run"
    echo ""
    echo "  Option 3 - Use the run script directly:"
    echo "    ./run.sh"
    echo ""
fi
