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
if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
    echo ""
    echo "  WARNING: ANTHROPIC_API_KEY is not set."
    echo "  Add it to your shell config or run:"
    echo "    export ANTHROPIC_API_KEY='sk-ant-...'"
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
