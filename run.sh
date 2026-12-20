#!/usr/bin/env bash
# FocusGuard launcher (Linux / macOS) - Copyright (c) 2026 Alvis Emerin Jobi, MIT License
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then echo "Not installed yet. Run ./install.sh first."; exit 1; fi
exec .venv/bin/python main.py "$@"
