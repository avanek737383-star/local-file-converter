#!/bin/bash
# Local File & Media Converter Launcher
cd "$HOME/offline-file-converter" || exit 1

# Activate Python virtual environment
source "$HOME/offline-file-converter/venv/bin/activate"

# Launch converter service with Tailscale support
python launch.py
