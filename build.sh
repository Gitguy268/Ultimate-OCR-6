#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
name=${1:?Specify model name}
run=${2:-runs/pilot}
out=${3:-build}
case "$name" in Ultimate-OCR-6|Ultimate-OCR-6-Autocorrect) ;; *) exit 2 ;; esac
dir="$out/$name"
converter=${LLAMA_CPP:?Set LLAMA_CPP to llama.cpp checkout}/convert_hf_to_gguf.py
python merge.py "$name" --run "$run" --output "$out"
tmp="$dir/decoder-bf16.gguf"
"${CONVERT_PYTHON:-python}" "$converter" "$dir" --outtype bf16 --outfile "$tmp"
"${CONVERT_PYTHON:-python}" "$converter" "$dir" --mmproj --outtype bf16 --outfile "$dir/mmproj.gguf"
for q in Q5_K_M Q8_0; do
    fused="$dir/fused-$q.gguf"
    llama-quantize "$tmp" "$fused" "$q" 4
    "${CONVERT_PYTHON:-python}" webia_gguf.py "$fused" "$dir/$name-$q.gguf"
    rm "$fused"
done
rm "$tmp"
(cd "$dir" && shasum -a 256 ./* | sed 's|  ./|  |' > ../"$name".sha && mv ../"$name".sha SHA256SUMS)
