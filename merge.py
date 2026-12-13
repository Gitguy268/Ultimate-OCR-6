"""Merge trained residuals into the matching base tensors once."""
import argparse
import hashlib
import json
import os
from safetensors import safe_open
import shutil
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent

def merge(base, out, model, run):
    if base.resolve() == out.resolve():
        raise ValueError("Choose a separate output directory")
    folder = run / model
    if folder.resolve().is_relative_to('/Volumes/SDrive/Ultimate-OCR-6/private'):
        raise ValueError('Private adapters cannot be merged here')
    out.parent.mkdir(exist_ok=True,parents=True)
    reserve = 20 if out.resolve().is_relative_to('/Volumes/SDrive') else 3
    if shutil.disk_usage(out.parent).free < (reserve+6)*1024**3:
        raise OSError('Insufficient export space')
    local=folder/'adapter.safetensors'
    with safe_open(local,framework='pt') as f:
        meta=f.metadata() or {}
        if meta.get('model')!=model or 'examples' not in meta or 'private' in meta:
            raise ValueError('Wrong adapter or private data')
        delta={k:f.get_tensor(k) for k in f.keys()}
    if 'OCR6_BASE' in os.environ and 'base_sha256' not in meta:
        raise ValueError('OCR6_BASE requires a base-pinned adapter')
    if 'base_sha256' in meta:
        with (base/'model.safetensors').open('rb') as src:
            if hashlib.file_digest(src,'sha256').hexdigest() != meta['base_sha256']:
                raise ValueError('Adapter requires its exact training base')
    tensors = load_file(base/'model.safetensors')
    changed = []
    torch.set_num_threads(4)
    for k in sorted(delta):
        if not k.endswith('.a.weight'):
            continue
        key = k.removesuffix('a.weight')
        dst = key + 'weight'
        original = tensors[dst]
        update = 2 * delta[key+'b.weight'] @ delta[k]
        merged = (original.float() + update).to(original.dtype)
        if not torch.isfinite(merged).all() or torch.equal(merged, original):
            raise ValueError(dst)
        tensors[dst] = merged
        changed.append(dst)
    if len(changed) not in (14,15) or len(delta)!=2*len(changed):
        raise ValueError('Unexpected parameter count')
    out.mkdir(parents=True,exist_ok=False)
    for fn in ['config.json','chat_template.jinja','processor_config.json','tokenizer_config.json','tokenizer.json']:
        shutil.copyfile(base/fn,out/fn)
    if (base/'generation_config.json').is_file():
        shutil.copyfile(base/'generation_config.json',out/'generation_config.json')
    shutil.copyfile(ROOT/'LICENSE',out/'LICENSE')
    shutil.copyfile(ROOT/('NOTICE-notes' if 'base_sha256' in meta else 'NOTICE'),out/'NOTICE')
    metrics=folder/'training.json'
    record=json.loads(metrics.read_text())
    record['exported_examples']=int(meta['examples'])
    (out/'training.json').write_text(json.dumps(record,indent=2)+'\n')
    save_file(tensors, out/'model.safetensors.tmp',metadata={'format':'pt'})
    (out/'model.safetensors.tmp').replace(out/'model.safetensors')
    print(model, 'merged',len(changed),'projections')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model',choices=['Ultimate-OCR-6','Ultimate-OCR-6-Autocorrect'])
    p.add_argument('--base',type=Path,default=Path(os.getenv('OCR5_DIR','/Volumes/SDrive/Ultimate-OCR-5/build')))
    p.add_argument('--output',type=Path,default=ROOT/'build')
    p.add_argument('--run',type=Path,default=ROOT/'runs/pilot')
    args=p.parse_args()
    base = args.base/args.model.replace('-6','-5')
    if 'OCR6_BASE' in os.environ:
        base = Path(os.environ['OCR6_BASE'])
    merge(base,args.output/args.model,args.model,args.run)
