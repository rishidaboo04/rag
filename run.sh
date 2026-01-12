#!/bin/bash
# =============================================================================
# RAG Demo Application Run Script (Linux/Mac)
# =============================================================================
# Quick script to activate venv and run the application.
# Assumes setup.sh has already been run.
# =============================================================================

set -e

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "Virtual environment not found. Run setup.sh first."
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

echo ""
echo "========================================"
echo "   Starting RAG Demo Application"
echo "========================================"
echo ""
echo "Access the app at: http://localhost:8000"
echo "API docs at:       http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python app.py
