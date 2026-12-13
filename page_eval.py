"""Full-page OCR measurements. Only page IDs and metrics leave the evaluator."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from PIL import Image, ImageOps

from benchmark import measure, summarize
from ocr import Reader, guard_rewrite, thumbnail

GNHK = '0394cdaad9ef1254c752dd5a0c016784041af3c58d29ee537a8869b6c8e48922'
WARLET = 'dfa37fb96d88af4e1e4a4560b288e0882ae6cc986c123712628dbcffa3797fa2'

def checked(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected evaluation file: {path}')
    return path

def english(annotations):
    lines = defaultdict(list)
    for word in annotations:
        if word['type'] != 'H' or '%' in word['text'] or not word['text'].strip():
            return ''
        left = min(word['polygon'][f'x{i}'] for i in range(4))
        lines[word['line_idx']].append((left, word['text']))
    return '\n'.join(' '.join(t.strip() for _, t in sorted(lines[k])) for k in sorted(lines))

def pages(gnhk, warlet):
    import pyarrow.parquet as pq
    with ZipFile(checked(warlet, WARLET)) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith('.xml'):
                continue
            root = ET.fromstring(archive.read(name))
            lines = root.findall('.//{*}TextLine/{*}TextEquiv/{*}Unicode')
            if not lines or any(not line.text for line in lines):
                raise ValueError(name)
            image = Image.open(io.BytesIO(archive.read(name[:-4]+'.jpg')))
            yield 'nl', Path(name).stem, image.convert('RGB'), '\n'.join(line.text.strip() for line in lines)
    count = 0
    for batch in pq.ParquetFile(checked(gnhk, GNHK)).iter_batches(batch_size=4):
        for row in batch.to_pylist():
            ref = english(json.loads(row['annotations']))
            if not 120 <= len(ref) <= 450 or len(ref.splitlines()) < 5:
                continue
            image = Image.open(io.BytesIO(row['image']['bytes']))
            yield 'en', row['filename'], ImageOps.exif_transpose(image).convert('RGB'), ref
            count += 1
            if count == 12:
                return
    raise ValueError('Missing English test pages')

def evaluate(samples, reader, auto=None):
    totals = defaultdict(Counter)
    rows = []
    for lang, name, image, ref in samples:
        image = thumbnail(image, 1600)
        literal = reader(image)
        outputs = {'literal': literal}
        if auto:
            outputs['auto'] = auto(image)
            outputs['guarded'] = guard_rewrite(literal, outputs['auto'])[0]
        for mode, pred in outputs.items():
            score = measure(ref, pred)
            score['replacement_chars'] = pred.count('\ufffd')
            totals[lang+'-'+mode].update(score)
            rows.append(dict(language=lang, page=name, mode=mode, **score))
        print(lang, name, len(ref), rows[-1]['char_errors'], file=sys.stderr, flush=True)
    return dict(groups={k:summarize(v) for k,v in totals.items()}, rows=rows)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('gnhk', type=Path)
    p.add_argument('warlet', type=Path)
    p.add_argument('folder', type=Path)
    p.add_argument('--auto', type=Path)
    args = p.parse_args()
    result = evaluate(pages(args.gnhk, args.warlet), Reader(folder=args.folder),
                      Reader(True, args.auto) if args.auto else None)
    print(json.dumps(result, indent=2))
