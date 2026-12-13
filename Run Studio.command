#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
py=python3
if [ -x "$HOME/.venvs/hf-ov/bin/python" ]; then py="$HOME/.venvs/hf-ov/bin/python"; fi
if [ -x .venv/bin/python ]; then py=.venv/bin/python; fi
if [ -d .runtime/cv2 ]; then export PYTHONPATH="$PWD/.runtime"; fi
exec "$py" studio.py "$@"
