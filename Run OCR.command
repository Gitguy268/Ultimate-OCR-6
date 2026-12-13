#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
py=python3
if [ -d .runtime/cv2 ]; then export PYTHONPATH="$PWD/.runtime"; fi
if [ -x "$HOME/.venvs/hf-ov/bin/python" ]; then py="$HOME/.venvs/hf-ov/bin/python"; fi
if [ -x .venv/bin/python ]; then py=.venv/bin/python; fi
if [ $# -eq 0 ]; then
  echo 'Drag the file here and press Return.'
  read -r path
  path=${path% }
  path=${path#\'}
  path=${path%\'}
  path=${path//\\ / }
  set -- "$path"
fi
dest="$HOME/Downloads/OCR-$(date +%Y%m%d-%H%M%S)"
"$py" ocr.py "$@" --out "$dest"
echo "Saved text.txt and description.md in $dest"
