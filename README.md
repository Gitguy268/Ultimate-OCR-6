# Ultimate-OCR-6 Studio

**Experimental release for macOS.** Transcribe Dutch and English images and documents locally, review uncertain words against the page and optionally apply guarded spelling corrections. The reader and Autocorrect model each start directly from Xiaomi-OCR-0.

[Reader](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-6) · [Autocorrect](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-6-Autocorrect) · [Synthetic dataset](https://huggingface.co/datasets/Lucasgitguy-co/Ultimate-OCR-6-Synthetic) · [Evaluation and training](benchmarks/notes/README.md)

## Accuracy

On six historical Dutch letters and twelve English handwritten pages, the Q8 reader made 1,012 character errors in 7,913 characters. The v5 Q5 baseline made 964. The new reader made fewer word errors, 538 versus 546. Most of the gain on one separate development photo came from marking crossed-out text. Check the original before relying on any transcription, especially names, dates, line breaks and numbers. Modern Dutch note photos still need independent validation.

## Install

Use Python 3.12 with Tk, llama.cpp with `llama-mtmd-cli`, Tesseract and Poppler. From a fresh checkout, install the Python packages and download both Q8 readers with their matching projectors. The installer verifies file hashes. It refuses to overwrite different files in an existing build directory.

```sh
git clone https://github.com/Gitguy268/Ultimate-OCR-6.git
cd Ultimate-OCR-6
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py --autocorrect --no-vision
```

For smaller downloads add `--quant Q5_K_M` to the fetch command. Omit `--autocorrect` for the literal model alone. Omit `--no-vision` to download the optional caption model. To verify a complete model snapshot, run `shasum -a 256 -c SHA256SUMS` inside that model directory.

## Start

Open **Run Studio.command** for a single image. Choose a file, wait for the local reading, then click a word to locate it on the page. Double-click to zoom in, or use the plus and minus buttons. Tab selects the next uncertain word. Type a replacement or choose an alternative, then press Return to approve. Escape reverts to the starting reading. Command-S saves to a new folder. Saving again prompts for a destination and preserves the earlier review in its own folder. Approximate locations are marked. The app does not claim that every visible word was detected.

For command-line use, choose a new output directory for each run.

```sh
python ocr.py scan.jpg report.pdf --caption off --out reports
python ocr.py note.png --handwriting --caption off --out note
python ocr.py note.png --handwriting --autocorrect --mode accurate --caption off --out revised
python studio.py note.png --autocorrect
```

The runner writes **text.txt** and **description.md**. Office, PDF and plain-text inputs retain usable native text. Embedded pictures may duplicate text. Use --force-ocr to bypass a PDF text layer, --lang nld+eng with the Tesseract language packs, and --caption off to skip the optional VisionPsy2 caption. Keep the original with the transcript. A caption can invent details.

## Handwriting

| Mode | Work performed |
| --- | --- |
| fast | One page reading and local geometry. Autocorrect and captions add separate calls when enabled. |
| balanced | Default. Page context plus verification of suspicious lines and up to eight ambiguous words. |
| accurate | Additional shadow and contrast views, overlapping paragraphs, masked lines, word and character checks. |
| maximum | Adds available local v4, v5 and VisionPsy2 readings, ink crops and exhaustive character comparisons. Can be very slow. |

--profile NAME adds optional personal suggestions to a chosen mode. Use --rotate -90 or --rotate 180 for a page facing the wrong way. Automatic projection scoring estimates the baseline axis and tilt. It cannot reliably distinguish upside-down letters. The full image is retained for detailed crops. The context view is bounded to 1600 pixels. Deskewing and perspective correction resample the source without generating ink. Page boundaries, strikeouts, curvature, word coordinates, colour separation and blur are estimates. Ambiguous regions appear in the report. Character checks divide the estimated word box and can cut through connected letters.

Use --vocabulary terms.txt for one term per line to rank visual alternatives. The literal model may still make spelling errors. Autocorrect runs separately. The local guard checks each line for recognized case-sensitive edits, preserving protected identifiers and rejecting page proposals with a different line count. It can miss valid corrections. It cannot undo a translation already present in the literal reading. Names, mixed-language notes, numbers, check marks, formulas and signatures require human verification. Unicode and model-produced LaTeX pass through as read. There is no verified equation parser or signature recognition.

The offline reviewer highlights word scores in green, amber and red. Scores reflect crop agreement, location uncertainty, image checks and optional CTC probabilities. They are provisional estimates. Never treat them as calibrated probabilities. --specialist runs/ctc/specialist.safetensors explicitly enables experimental CTC suggestions in accurate or maximum. The specialist does not replace the transcript.

## Private profiles

```sh
python studio.py note.png --profile mynotes
python personal.py mynotes summary
python personal.py mynotes fit
python personal.py mynotes rollback
python ocr.py note.png --handwriting --profile mynotes --out /Volumes/SDrive/Ultimate-OCR-6/private/mynotes/result-01
```

A profile requires a writable SDrive mount with at least 21 GiB free. Its temporary files, local SQLite database, profile output and adapter versions live below /Volumes/SDrive/Ultimate-OCR-6/private/NAME. There is no internal-drive fallback. Profiles are local files without application-level encryption. Protect the physical drive. **Learn approved words on SDrive** starts off. Only explicit approvals with located crops can enter the profile. Check the highlighted box first. Personal fitting uses at least ten distinct page hashes, holds out every fifth sorted page, and saves an adapter only if validation loss beats the original v5 reader. The previous version is retained for rollback. Personal results never qualify a public model. Treat originals already on your computer as separate files.

## Earlier v5-based pilot

For the released weights, follow the [direct training instructions](benchmarks/notes/README.md#reproduction). The earlier pilot models use the corresponding v5 BF16 sources from OCR5_DIR, defaulting to /Volumes/SDrive/Ultimate-OCR-5/build. Use requirements-training.txt for training and BF16 inference. Local macOS fonts are required for rendering and integrity checks. The training scripts run one model at a time on CPU. The original 256-example pilot and the later failed regression runs are documented in [RESULTS.md](RESULTS.md). Use a separate working directory for pilot builds.

```sh
python -m pip install -r requirements-training.txt
python corpus.py
bash pilot.sh
python specialist.py
python specialist.py --epochs 5
python train.py --only raw --count 32 --rank 16 --out runs/rank16
python train.py --only raw --count 32 --vision --out runs/vision
python -m unittest -v
```

Use a new data directory for regeneration. The default experiment uses 2,000 renderings, 42 validation examples and 42 test examples. No writer font, duplicate image hash, page or exact literal text spans pilot splits. Two corrected training answers also occurred in the original test set. Both were beyond the 256-example model subset. The separate public dataset fixes both collisions. The same phrase templates may recur. Font masks, margins, metadata, deterministic labels and raster hashes are checked. Render checks do not establish human legibility. The initial evaluation uses 16 validation examples for loss. Four examples are stacked vertically per forward pass, with two passes per optimizer step. Training keeps three recent resumable states and the best improving adapter. Rerunning the same configuration resumes it. A different rank or visual scope needs its own output folder. Do not expand toward 26,000 examples without independently measured gains.

### Public synthetic edition

[Dataset card](DATASET.md) covers the 2,084 public examples. This edition uses newly rendered, open-font images. Rebuilding requires the original pilot manifests and the five specific OFL font files identified by hash in public_dataset.py. The release environment used Python 3.12, Pillow 13.0.0 and NumPy 2.5.5. The public package itself loads independently of the generator and fonts.

```sh
python public_dataset.py /path/to/verified-fonts release/datasets/Ultimate-OCR-6-Synthetic
```

### Additional data

With [PenGPT](https://github.com/greydanus/pengpt) installed locally, put its inference directory on PYTHONPATH and run `python sources.py /path/to/hand.npz`. Candidates are excluded from training by default. Review stroke fidelity, permitted uses and attribution before preparing manifests. The training loader accepts reviewed local JSONL rows for [GNHK](https://github.com/GoodNotes/GNHK-dataset), [CATMuS Modern](https://huggingface.co/datasets/CATMuS/modern), PenGPT, [LvW-Handwriting](https://github.com/Gitguy268/LvW-Handwriting) or a Dutch collection through sources.approved. This is a manifest interface, not a bulk downloader. Preserve source, origin, attribution, license, language, writer, page, image path, SHA-256, text, corrected text, split, category and transformation history. CATMuS rows must be handwritten. Mark training_rights_verified and verified true only after checking those facts. Ignore uncertain writer identities and hold out complete pages before any transformations. Do not admit restricted data. No teacher predictions were used.

### Build and test

Set LLAMA_CPP to the local llama.cpp checkout and CONVERT_PYTHON to the Python executable with its conversion dependencies including gguf-py. The tested converter revision was 1579b02. build.sh separates the fused Qwen3.5 tensors for Webia, then verifies every tensor. The repacker expects this specific architecture and a converter that emits fused projections. Each export needs a new, empty destination. SHA256SUMS covers the BF16 model, GGUFs, projector, configuration and notices. The optional Webia packaging command makes separate hard-linked folders on the same filesystem. Copy a single folder containing one decoder, mmproj.gguf and webia.json into the Webia models directory. Send a picture with “Extract the text in the image.” Webia runs the raw reader without Studio’s checks.

```sh
bash build.sh Ultimate-OCR-6 runs/first256 build/selected
bash build.sh Ultimate-OCR-6-Autocorrect runs/first256 build/selected
python webia.py build/selected/Ultimate-OCR-6 build/selected/Ultimate-OCR-6-Autocorrect
node webia.mjs ~/Downloads/WEBIA/webia/lib build/selected/Ultimate-OCR-6*
python benchmark.py v5 --limit 8
python benchmark.py build/selected/Ultimate-OCR-6 --limit 8
python benchmark.py build/selected/Ultimate-OCR-6-Autocorrect --auto --limit 8
python evaluate.py build/selected/Ultimate-OCR-6
python modes.py
python benchmark.py build/selected/Ultimate-OCR-6/Ultimate-OCR-6-Q8_0.gguf --challenge
python benchmark.py v5 --digits
python forms_eval.py /path/to/funsd-test.parquet v5
node webia_engine.mjs ~/Downloads/WEBIA/webia build/selected/Ultimate-OCR-6/Ultimate-OCR-6-Q8_0.gguf release/datasets/Ultimate-OCR-6-Synthetic/test/0010.jpg "06 0325 0046"
```

The extra evaluation commands use scikit-learn for the digits test and pyarrow for FUNSD. forms_eval.py verifies the test parquet hash and reports aggregate metrics. The Webia engine test uses a trusted local Webia installation with Node 26 and one CPU worker. It exercises its actual WebAssembly decoder and projector without a browser. Use webia.mjs for the faster metadata-only test.

benchmark.py accepts a GGUF path, an adapter folder, a CTC safetensors file, or v4, v5, v5-auto and vision. Omit --limit for the full synthetic set plus paragraph and page composites. Only use the public benchmark tool with nonprivate examples. development.py reads an image and a reference in memory with the local BF16 model and prints aggregate metrics. Keep development examples out of training and independent tests.

Apache License 2.0 for the source. See [NOTICE-notes](NOTICE-notes) for the released weights. [NOTICE](NOTICE) records the earlier experiments, including v4’s IAM use. No images, fonts, proprietary data, personal adapters or external teacher models are licensed or distributed here.
