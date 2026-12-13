#!/usr/bin/env bash
# Run once on the cluster login node:  bash setup_env.sh
set -euo pipefail
PY=${PYTHON:-python3.12}
$PY -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126   # match your CUDA driver
pip install -r requirements.txt
python -m pytest -q tests && echo "Environment OK"
