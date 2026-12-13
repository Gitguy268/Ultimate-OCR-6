"""Create separate, local Webia folders for each model and quantization."""
import argparse
import hashlib
import json
import os
from pathlib import Path

def package(folder):
    hashes=dict(line.split('  ',1)[::-1] for line in (folder/'SHA256SUMS').read_text().splitlines())
    for q in ['Q5_K_M','Q8_0']:
        key=f'{folder.name}-{q}'
        if folder.name not in ('Ultimate-OCR-6','Ultimate-OCR-6-Autocorrect'):
            raise ValueError('Unknown model')
        out=folder.parent/'Webia'/key
        files=[]
        for file in [f'{key}.gguf','mmproj.gguf']:
            path=folder/file
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=hashes[file]:
                    raise ValueError(f'Checksum failed for {file}')
            if file!='mmproj.gguf':
                with path.open('rb') as f:
                    header=f.read(32*1024**2)
                if b'blk.0.ssm_beta.weight' not in header or b'blk.0.attn_gate.weight' not in header:
                    raise ValueError('Webia requires split tensors. Rebuild with build.sh')
            files.append(dict(path=file,size=path.stat().st_size,sha256=hashes[file]))
        out.mkdir(parents=True,exist_ok=False)
        for file in [row['path'] for row in files]+['LICENSE','NOTICE']:
            os.link(folder/file,out/file)
        manifest=dict(webia=1,id=key,name=key+' (experimental)',kind='chat',engine='gguf',vision=True,
                      licence='Apache-2.0',files=files)
        (out/'webia.json').write_text(json.dumps(manifest,indent=2))
        print(out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path,nargs='+')
    for folder in p.parse_args().folder:
        package(folder)
