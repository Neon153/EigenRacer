#!/usr/bin/env bash
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Bitte zuerst ./setup_linux.sh ausführen."; exit 1; }
exec .venv/bin/python main.py "$@"
