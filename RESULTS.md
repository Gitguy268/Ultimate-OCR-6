# Development measurements

These are local experiments on an Apple M4 with 16 GB unified memory. The [experimental release results](benchmarks/notes/README.md) cover the published reader and Autocorrect models. The v5-based pilot weights described below remain local.

## Direct note models

See [full-page results, training histories and reproduction commands](benchmarks/notes/README.md) for the later pair trained directly from Xiaomi-OCR-0. The sections below document the earlier v5-based experiments.

## Release candidate checks

The selected models use the 256-example adapters. The later checkpoints and the handwriting specialist remain excluded. Studio now prefers Q8 when installed. Q5 remains available for a smaller download. Differences of one or two errors in a small test can easily change on another page.

### New synthetic challenge

The [16 new cases](challenge.py) use Marker Felt, Snell Roundhand and Baskerville, with new templates and no training on those images. They include Dutch, English, mixed text, numeric fields, two printed documents, a paragraph and a page. Raw literal scores include whitespace. Autocorrect scores compare against two intentional spelling fixes. For the guarded pipeline the literal and proposed text came from the corresponding quantization. v5 was tested at Q5. These comparisons informed the choice of Q8 for local use.

| Reader | Literal edits / 616 | Raw Autocorrect edits / 617 | Guarded edits / 617 |
| --- | ---: | ---: | ---: |
| v4 dynamic Q5 | 15 | — | — |
| v5 Q5 | 2 | 6 | 3 |
| VisionPsy2 Q8 | 10 | — | — |
| v6 Q5 | 5 | 4 | 6 |
| v6 Q8 | 1 | 6 | 2 |
| Experimental CTC | 465 | — | — |

The Q8 literal model made one word error out of 122 words. It confused O and 0 in an order identifier. The guarded Q8 result also left a Dutch typo unchanged. Raw Autocorrect changed a username in both quantizations. The local guard rejected that edit, retained the mixed-language phrasing and allowed the English spelling correction. No full translation was observed in the small mixed-language subset. All four v6 exports retained line counts and passed both printed documents. See [predictions](benchmarks/challenge/) and [guard decisions](benchmarks/challenge/guard.json).

### Real handwritten fields

The first column measures single fields on five scanned [FUNSD](https://guillaumejaume.github.io/FUNSD/) test forms, using six manually selected crops with 40 total reference characters. The scorer removes spacing and punctuation except slashes and compares lowercase alphanumeric content. v4 and its descendants have seen FUNSD training data. The second column measures edits after removing whitespace on two sheets of 50 digits assembled from upsampled 8 × 8 handwritten bitmaps. These samples test narrow tasks and cannot establish sentence-level accuracy or independent writer performance.

| Raw decoder | Exact form fields / 6 | Digit edits / 100 |
| --- | ---: | ---: |
| v4 Q5 | 5 | 4 |
| v5 Q5 | 5 | 4 |
| v5 Autocorrect Q5 | 5 | 4 |
| VisionPsy2 Q8 | 5 | 3 |
| v6 Q5 | 5 | 4 |
| v6 Q8 | 5 | 4 |
| v6 Autocorrect Q5 | 5 | 6 |
| v6 Autocorrect Q8 | 5 | 3 |
| Experimental CTC | 0 | — |

[Form metrics](benchmarks/forms/) are aggregates only. The [digit reports](benchmarks/digits/) retain whitespace in their raw metrics. Digit labels came from E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The test draws 100 indices without replacement with seed 311 from the scikit-learn copy. It rescales the tiles and arranges them in ten rows. No images from either source are distributed. Neither dataset was used for new v6 training.

### Packaging and privacy

Webia accepted the original GGUF metadata but its bundled engine failed when loading the fused projections. The final candidate decoders separate the two affected projection pairs in 18 layers without requantization. Each repack checked all 320 resulting tensor payloads against the original byte ranges. Both [repacked Q8 models](benchmarks/repacked/) produced identical text to their original exports on all 16 challenge images. Both BF16 checkpoints, both Q8 decoders and both Q5 decoders reproduced the same 12-character number field. All four decoder/projector pairs passed [Webia CPU inference](benchmarks/webia-compatible.txt) with the installed WebAssembly engine under Node 26. Literal Q5 also read a three-line invoice exactly in that engine. Browser interaction and WebGPU remain untested.

The reviewer passed an offline two-save test that preserved the first review. An isolated ten-page synthetic profile exercised actual adapter fitting with a mocked drive check. Validation loss fell from 0.0025 to 0.0002. Its temporary adapter had 28 tensors marked private and was discarded. These artificial crops do not measure personalization quality. The real SDrive denied writes. No personal example or private adapter is included.

The public [synthetic edition](DATASET.md) was re-rendered with OFL fonts and two replacement training prompts. A local Hugging Face ImageFolder load verified all 2,084 images, labels and checksums. The release excludes pilot renderings, font files, personal documents, private adapters and training checkpoints.

## First 256 examples

The literal model’s validation loss fell from 1.0682 to 0.9219 in 231.8 seconds. Autocorrect fell from 1.1817 to 1.0507 in 300.4 seconds. Training peaked at 5.42 and 5.78 GiB process RSS respectively. These times exclude model loading and initial validation. Some timings overlap inference or export. PyTorch reported MPS unavailable and MLX reported no Metal device. CPU was the only available training backend.

Eight synthetic test images contain 226 characters and 44 words. Each row uses the same inputs. Character errors include punctuation and whitespace. The small test contains one printed invoice, six synthetic handwritten lines covering different conditions and one calculation. Treat these numbers as smoke tests.

| Raw decoder | Character errors | CER | Exact numeric fields |
| --- | ---: | ---: | ---: |
| v4 dynamic Q5 | 6 | 2.65% | 12/13 |
| v5 Q5 | 9 | 3.98% | 12/12 |
| VisionPsy2 Q8 | 6 | 2.65% | 12/12 |
| v6 literal Q5 | 6 | 2.65% | 12/12 |
| v6 literal Q8 | 5 | 2.21% | 12/12 |

On the separate four-page v5 prompt regression, both v6 Q5 exports had zero errors in 174 whitespace-normalized characters. This does not establish parity for other printed material. The raw literal Q5 model misspelled *vandaag* and replaced a multiplication sign with x. Both Q5 and Q8 lost spacing in an equation.

### Autocorrect

Against corrected targets, the v5 Autocorrect raw decoder made 9 errors. The two v6 Autocorrect decoders made 5 each. The conservative guard scored 7 errors with the Q5 pair and 6 with Q8. It rejected a foreign character inserted in a Dutch word but also rejected a correct mathematical spacing change. See [the full guard comparison](benchmarks/guard.json). Raw GGUF results alongside this file use literal references, so an intentional spelling fix counts as a change there.

### Local workflow

A single 12-character synthetic number field was read correctly in all four modes. This timing probe predates minor layout refinements. Peak memory is the larger of the parent and child process maxima, not simultaneous system memory. A real photograph can take considerably longer.

| Mode | Seconds | Peak process MiB |
| --- | ---: | ---: |
| Fast | 2.2 | 1568 |
| Balanced | 20.6 | 1590 |
| Accurate | 25.2 | 1591 |
| Maximum | 63.1 | 1856 |

The initial metadata check was superseded by the engine tests above. No personal samples were used for training.

## Remaining release checks

The comparison lacks independent Dutch and English photographs of complete handwritten notes, unseen personal pages, a translation challenge set large enough to validate the target, calibrated confidence and end-to-end browser tests. Local TrOCR, GLM-OCR, OCRia-nano and PenGPT weights were unavailable. The shell could not resolve external hosts for downloads. No distillation was attempted. The specialist remains opt-in. The pilot stopped before the proposed 26,000-example run.

## 2,000-example literal run

The best validation loss was 0.8584 at 1,536 examples. At 2,000 examples it was 0.8750 after 1,577 seconds of training and intermediate checks. Both Q5 and Q8 exports from the selected adapter made 4 character errors on the eight smoke images, fewer than the earlier adapter. However, each added two false numeric fields inside Dutch words. Each incurred 2 numeric edit errors in 14 aligned fields. Q5 dropped the euro sign and a space on the printed prompt test. The larger pilot stays outside the default model path.

| Q5 reader or independent baseline | Four-line paragraph errors / 147 | Ten-line page errors / 282 |
| --- | ---: | ---: |
| v4 | 3 | 11 |
| v5 | 5 | 6 |
| VisionPsy2 Q8 | 0 | 2 |
| v6, 256 examples | 1 | 2 |
| v6, 1,536 examples | 9 | 11 |

These composites reuse the same synthetic source lines, with the paragraph repeated on the page. They measure sensitivity to layout. They do not add independent writers. The v4 model flattened newlines. The other readers retained the line counts. [Composite predictions](benchmarks/composites/) and [advanced pilot reports](benchmarks/pilot/) include the mistakes. Because these comparisons informed the choice of local defaults, a public release needs a new, untouched evaluation set.

## 2,000-example Autocorrect run

Validation loss reached 0.9650 after 1,536 examples and ended at 0.9736 after 1,538 seconds. On the synthetic smoke test, both later Autocorrect quantizations repeated a letter until the 180-token limit. Each made 180 character edits against the corrected reference. The guard rejected that repetition and reduced the error count to 5 using its companion literal model. The printed regression passed. [Raw and guarded results](benchmarks/pilot/guard.json) are retained.

Both rejected 1,536-example exports were built and verified, then their redundant full binaries were removed to recover about 6 GiB. The adapters, resumable checkpoints and build instructions remain available. The **256-example pairs** served as local pilot defaults. None of these pilot checkpoints are included in the release.

## Small adaptation comparison

All three short runs used the same first 32 samples and 16 validation samples. Starting loss was 1.0682. Rank 8 with only language projections reached 1.0527. Rank 16 reached 1.0371. Rank 8 with the final visual merger projection reached 1.0507. These are exploratory loss comparisons. Neither additional variant has passed a decoding benchmark. [Training histories](benchmarks/training/) include sample counts, loss, time and memory measurements.

## Character specialist

The independent model has 31,020,864 parameters. It trained on the same 1,743 single-line samples, excluding the 257 multiline invoices. After one pass it made 223 character errors across 226 reference characters on the eight smoke images. After five passes, the best validation CER was 40.94%. That checkpoint made 146 character errors on the smoke set, including 40 on the multiline invoice it was never designed to read. It also missed every numeric field. [Training history](benchmarks/training/specialist.json) and [predictions](benchmarks/specialist-repeat.json) show why this reader remains disabled by default.

## Single development photograph

The 3946 × 2496 development image was evaluated in memory. Layout identified ten ink lines. The reference has 11 lines including a blank separator and contains strikeout markup. Whitespace, punctuation and that markup count toward the edit totals. No personal image, crop or transcript was written to this project.

| Reading | Character errors / 445 | CER | Word errors / 86 | WER |
| --- | ---: | ---: | ---: | ---: |
| Previously saved v5 reading | 81 | 18.20% | 30 | 34.88% |
| v6 literal, 256 examples, Balanced | 79 | 17.75% | 28 | 32.56% |

The relative character error reduction was 2.47%, below the 25% development target. The v6 result had two numeric edits and one net line deletion. The PyTorch evaluation loaded the local BF16 weights in float32 and used three CPU threads. It took 657.5 seconds and peaked at 5,596 MiB RSS, partly overlapping specialist training. This comparison uses an existing transcript from a different inference configuration. It does not isolate a training effect. No unseen personal pages were available for a personal accuracy estimate.
