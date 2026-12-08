#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "=== EigenRacer – Einrichtung (Linux) ==="
PY=${PYTHON:-python3}
$PY --version
[ -x .venv/bin/python ] || $PY -m venv .venv
VPY=.venv/bin/python
$VPY -m pip install --upgrade pip
echo "Installiere PyTorch mit CUDA (RTX 50xx braucht CUDA 12.8 oder neuer) ..."
$VPY -m pip install torch --index-url https://download.pytorch.org/whl/cu128 \
  || $VPY -m pip install torch --index-url https://download.pytorch.org/whl/cu130
$VPY -m pip install -r requirements.txt
$VPY check_gpu.py || true
echo "Fertig. Starten mit ./start_linux.sh"
