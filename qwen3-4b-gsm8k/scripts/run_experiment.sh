#!/bin/bash
# Source Colab credentials and run the resumable driver.
set -u
if [ -n "${COLAB_SETUP:-}" ]; then source "$COLAB_SETUP"; fi
cd "$(dirname "$0")/.."
exec python3 scripts/drive.py
