#!/bin/bash
# Setup script for LoopLM

echo "Setting up LoopLM environment..."

# Create venv if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate and install
source venv/bin/activate

echo "Installing dependencies..."
pip install --upgrade pip
pip install torch numpy matplotlib tqdm

echo ""
echo "Setup complete! Activate with:"
echo "  source venv/bin/activate"
echo ""
echo "Then run:"
echo "  python train.py"
