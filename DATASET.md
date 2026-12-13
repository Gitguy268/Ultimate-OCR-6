---
license: apache-2.0
language:
- nl
- en
task_categories:
- image-to-text
tags:
- ocr
- synthetic
- spelling-correction
size_categories:
- 1K<n<10K
---

# Ultimate-OCR-6 Synthetic

This collection contains 2,084 original rendered images with literal and spelling-corrected text. It covers Dutch, English, mixed sentences, arithmetic, invoices, symbols, crossed words and simulated noise. All names, examples and numbers were generated from templates. There are no photographs or personal corrections. Use it for OCR pipeline checks and spelling experiments. Scores on these images cannot establish accuracy on real handwriting.

## Use

Load the directory as an ImageFolder dataset with the Hugging Face datasets library.

```python
from datasets import load_dataset
data = load_dataset("imagefolder", data_dir="Ultimate-OCR-6-Synthetic")
row = data["train"][0]
print(row["text"], row["corrected"])
row["image"].show()
```

| Split | Images | Typefaces |
| --- | ---: | --- |
| train | 2,000 | STIX Two Text regular and italic, STIX Two Math |
| validation | 42 | Asana Math |
| test | 42 | Libertinus Math |

Each directory contains JPEG files and metadata.jsonl. The text field includes visible spelling errors, spaces, line breaks and struck words. The corrected field applies a small Dutch and English spelling list. It leaves numbers, punctuation and layout intact. A strike_word value of 2 marks a line drawn over the second word. Zero means no added strike. The writer field identifies a typeface. Page, split, language, category, source, origin, seed, transforms, license and SHA-256 identify each example. Language und denotes numerical or symbolic material.

## Provenance and limits

The historical pilot used a separate local rendering. The released models use the generator in train_notes.py. This public edition reuses 2,082 of its labels, with new images throughout. Two training prompts were replaced because their corrected forms overlapped held-out answers. No exact literal or corrected string, typeface, image hash or page crosses public splits. Templates recur and some corrected labels repeat within a split. The test labels have been used during development. Do not treat them as independent evidence for a new release. Shadows and simulated scribbles may obscure characters. Integrity checks cover glyph availability, bounds and split separation. Human legibility has only been spot checked.

The images and labels are provided under Apache 2.0. The typefaces are under the SIL Open Font License 1.1 and are excluded from this package. Credits go to the [STIX Fonts Project](https://github.com/stipub/stixfonts), [Libertinus Project](https://github.com/alerque/libertinus) and [Asana Math](https://ctan.org/pkg/asana-math) by Apostolos Syropoulos and contributors. See the [OFL FAQ on artwork](https://openfontlicense.org/ofl-faq/). The Studio repository contains corpus.py and public_dataset.py with the generator and font checksums.
