#!/usr/bin/env bash
set -euo pipefail

echo "=== NEUROTRACE X Setup ==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt

echo "=== Downloading open-access research datasets ==="
python ml/data/download_datasets.py

echo "=== Training ML models ==="
python scripts/train_all.py

echo "=== Installing frontend dependencies ==="
pushd frontend >/dev/null
npm install
npm run build
popd >/dev/null

echo "Setup complete. Start development servers via: python scripts/run_dev.py"
