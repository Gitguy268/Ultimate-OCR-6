# Full-page evaluation of the direct note models

Both models start from [Xiaomi-OCR-0](https://huggingface.co/xiaomi-research/Xiaomi-OCR-0/tree/bbd8cf8d21f256b3644b44cb860f3a7cecb93c30) with synthetic fine-tuning. The base weight hash is recorded in [training.json](training.json). This training path skips all prior Ultimate-OCR weights. The original v5-based experiments and their evaluation remain separate.

## Real pages

Each line below uses the same full-page images, the prompt “Extract the text in the image.”, a 1,600-pixel maximum edge, greedy decoding and a 2,048-token limit. The hardware was an Apple M4 with Metal. The tests compare the raw readers without line retries, external dictionaries or personal profiles. Character edits include spaces and newlines. Word edits use whitespace tokenization. Lower is better.

| Reader | Dutch edits / 5,236 | Dutch word edits / 998 | English edits / 2,677 | English word edits / 465 |
| --- | ---: | ---: | ---: | ---: |
| [v5 Q5](pages/v5-Q5_K_M.json) | 755 (14.42%) | 414 | 209 (7.81%) | 132 |
| [v6 Q5](pages/v6-Q5_K_M.json) | 780 (14.90%) | 410 | 226 (8.44%) | 128 |
| [v6 Q8](pages/v6-Q8_0.json) | 788 (15.05%) | 409 | 224 (8.37%) | 129 |

Both v6 variants made fewer word errors but more character errors in both languages. In English, Q8 lost 15 line breaks in the alignment and made six numeric edits compared with one line deletion and three numeric edits for v5. In Dutch, Q8 made eight numeric edits compared with 13 for v5. Treat these as development results for future work. Keep new acceptance pages separate.

The [final Q8 pair](pages/pair-Q8_0.json) used the same reader and the 192-page Autocorrect checkpoint. The guarded transcription had the same aggregate character and word error counts as the literal reading in both languages. The raw proposal had 786 character edits in Dutch and 241 in English. One proposal contained an invalid UTF-8 byte. The runner marks invalid bytes with the replacement character, and the guard did not pass it through. These pages have literal references and cannot establish spelling-correction accuracy.

The Dutch sample consists of all six complete scans in the [public NIOD WarLet example archive](https://doi.org/10.5281/zenodo.8108347), by Milan van Lange, Annelies van Nispen, Carlijn Keijzer and Muriël Bouman and contributors, CC BY 4.0. Transcriptions follow the PAGE XML line order. These historical letters date from 1935–1950. They do not measure contemporary phone-camera performance.

The English sample uses the official test split of [GoodNotes Handwriting Kollection](https://github.com/GoodNotes/GNHK-dataset) by A. W. C. Lee, J. Chung and M. Lee, ICDAR 2021, CC BY 4.0, via [the page-level Parquet mirror](https://huggingface.co/datasets/radhakrishnadeshpande/gnhk-pagelevel/tree/0189a76ad06a7df77f21b1fb6fb1fd12414b00f3). Take the first 12 pages with only handwritten labels, no percent markers, at least five lines and 120–450 characters. Apply EXIF rotation and order words by line index and horizontal position. This subset excludes hard-to-label pages. Earlier v4 training used the GNHK training split. No image, label or prediction from these two collections is included here. The base model's original training set is not fully disclosed.

## Development photograph

[Aggregate results](development.json) use the same local photo and reference as the original development check. All readers received the same deskewed 1,600-pixel context from the layout engine. No crops or private text are stored. Both Q5 and Q8 versions of the new literal reader made 43 edits in 445 characters, down from 81 with v5 Q5. Word errors fell from 30 to 26. Each model made three numeric edits. The new reader emitted all three Dutch strikeout markers. After removing the literal string `[doorgehaald]` from both sides and collapsing whitespace, the difference was 47 to 42 edits in 402 characters. The 46.9% reduction on the original metric therefore overstates the improvement on ordinary text. The photograph informed the annotation format and cannot serve as independent evidence.

## Training and regression checks

The direct reader uses 96 locally rendered pages. [Autocorrect](training-auto192.json) uses 192, including 77 extra pages with spelling corrections and protected handles, IDs or email addresses. The spelling list contains 12 entries. Both models tune 901,120 parameters using rank 16 across 14 language projections. The rendered training and validation pages share no exact page transcript or raster hash. They do share templates. Validation uses different typefaces and 9 or 21 pages respectively. The training hardware was an Apple M4 with PyTorch MPS. Both BF16 checkpoints and all four GGUFs read a synthetic number exactly. The four GGUF pairs also passed the installed Webia CPU engine check under Node 26. These checks do not cover the browser or WebGPU.

Each decoder passed the four printed prompts with zero whitespace-normalized edits in 174 characters. In the 16-image challenge, each literal model confused O and 0 once in 616 characters. Against the 617-character corrected target, the guarded pair made two errors. The English typo was corrected and the Dutch typo remained. Raw Autocorrect introduced unsupported changes, including changes to an email address on the separate spelling test.

| Corrected target | Literal edits | Raw Q8 | Guarded Q8 | Raw Q5 | Guarded Q5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 challenge images, 617 characters | 4 | 12 | 2 | 11 | 2 |
| 8 mixed-language pages, 877 characters | 4 | 7 | 4 | 4 | 4 |
| 4 spelling pages, 430 characters | 24 | 25 | 16 | 24 | 16 |

[Q8 predictions](spelling-Q8_0.json) and [Q5 predictions](spelling-Q5_K_M.json) use the 192-page Autocorrect export. The [earlier guard reports](pilot96/) use the rejected 96-page Autocorrect pilot. The scoring reference for the spelling pages includes a correction before a period. A valid correction requires a matching case-sensitive word on the same line. If any proposed edit on that line fails, the whole line stays literal. A change to the line count rejects the proposal for the page. Six of 12 intentional errors were fixed without accepting changes to identifiers in these four examples. These template checks do not establish open-ended spelling or translation quality.

## Reproduction

Use the training environment in the main README and install PyArrow for the public page test. Set OCR6_BASE to a local copy of the exact Xiaomi revision linked above. Set LLAMA_CPP and CONVERT_PYTHON as described in the main README. Use fresh output directories. For the two evaluation arguments, use the test Parquet from the GNHK mirror and the public Examples_HTR_Model.zip from NIOD. Both SHA-256 values are checked before parsing.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
python train_notes.py "$OCR6_BASE" runs/rebuild --device mps
python train_notes.py "$OCR6_BASE" runs/rebuild --device mps --auto
bash build.sh Ultimate-OCR-6 runs/rebuild build/rebuild
bash build.sh Ultimate-OCR-6-Autocorrect runs/rebuild build/rebuild
OCR_METAL=1 python page_eval.py test-00000-of-00001.parquet Examples_HTR_Model.zip build/rebuild/Ultimate-OCR-6 --auto build/rebuild/Ultimate-OCR-6-Autocorrect
python -m unittest -v
```

The CPU path is available by omitting the device flags and OCR_METAL setting. Numerical results can vary across hardware. The test inputs in challenge.py are generated by cases(), mixed_pages() and spelling_pages(). All three groups are separate from the page test.
