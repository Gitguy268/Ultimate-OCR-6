#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python train.py --count 256 --out runs/first256
for model in Ultimate-OCR-6 Ultimate-OCR-6-Autocorrect; do
    if [[ ! -e runs/pilot/$model ]]; then
        mkdir -p runs/pilot
        cp -R "runs/first256/$model" "runs/pilot/$model"
    fi
done
python train.py --count 2000
