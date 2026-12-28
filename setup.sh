#!/usr/bin/env bash
# Advanced RAG — one-shot setup for Linux (CachyOS / Arch / Ubuntu)
set -euo pipefail

echo "==> Creating virtual environment..."
python -m venv .venv
source .venv/bin/activate

echo "==> Installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt

echo "==> Checking for API key..."
if [[ -z "${LLM_API_KEY:-}" ]]; then
    echo ""
    echo "  WARNING: LLM_API_KEY is not set."
    echo "  Add it to your shell config or run:"
    echo "    export LLM_API_KEY='your-key'   (free from https://build.nvidia.com)"
    echo ""
fi

echo ""
echo "  Setup complete. To activate the environment:"
echo "    source .venv/bin/activate"
echo ""
echo "  Then run the demo:"
echo "    python -m examples.simple_query"
echo ""
echo "  Or run the test suite:"
echo "    python -m pytest tests/ --ignore=tests/test_retrieval.py -v"
