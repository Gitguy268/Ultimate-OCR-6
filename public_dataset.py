"""Re-render the synthetic pilot from seeds using only reviewed OFL fonts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from corpus import render

PILOT = '3f0b3e79db7404e90903b4b436255d2037bb215994140ef06100b1df37c77978'
FONTS = {
    'STIXTwoMath.otf':'3a5f3f26f40d5698b3c62dd085d48d6663696a3f80825aab8b553d5097518e8c',
    'STIXTwoText-Italic.ttf':'88c0e2e316eaff56eddc9e51e4850317e2a1e490bbf758b2dec4793aedba9c74',
    'STIXTwoText.ttf':'7962b8b7811e6a896c9a91a0bccbb5241047770eb24d4997c5cb5fe21d5c0df2',
    'LibertinusMath-Regular.otf':'e81bd44acbb7119c8f00128b36fecc5d980e10d2450a226ba52402ccf4da9d32',
    'Asana-Math.otf':'b0d9e681c08ff1f4dc6ebf085cc962585ec12cdbd25dc6225890b9f8fd12d568',
}
# The two original training labels collide with held-out answers after spelling fixes.
REPLACEMENTS = {1619:4139, 2452:5098}

def export(fonts,out):
    splits={'train':2000,'val':42,'test':42}
    manifests={s:Path(f'data/pilot/{s}.jsonl').read_bytes() for s in splits}
    if hashlib.sha256(b''.join(manifests.values())).hexdigest()!=PILOT:
        raise ValueError('Expected the original pilot manifests')
    for file,digest in FONTS.items():
        if hashlib.sha256((fonts/file).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Unreviewed font file {file}')
    out.mkdir(parents=True,exist_ok=False)
    owners={}
    seen=set()
    for split,count in splits.items():
        rows=manifests[split].splitlines()
        if len(rows)!=count:
            raise ValueError('Incomplete split')
        dst=out/('validation' if split=='val' else split)
        dst.mkdir()
        with (dst/'metadata.jsonl').open('x',encoding='utf-8') as stream:
            for index,line in enumerate(rows):
                original=json.loads(line)
                seed=int(original['page'].split('-')[1])
                if split=='train':
                    seed=REPLACEMENTS.get(seed,seed)
                raw,row=render(seed,split,public_fonts=fonts)
                if row['page']==original['page'] and any(row[k]!=original[k] for k in ('text','corrected','category')):
                    raise ValueError('Generated label changed')
                for k in ('text','corrected','writer','page','sha256'):
                    field='text' if k=='corrected' else k
                    if owners.setdefault((field,row[k]),split)!=split:
                        raise ValueError(f'Leaked {k} across splits')
                if row['text'] in seen:
                    raise ValueError('Duplicate text')
                seen.add(row['text'])
                row.update(file_name=f'{index:04}.jpg',split=dst.name,seed=seed,
                           origin='Ultimate-OCR-6 corpus.py',strike_word=2 if row['category']=='crossed' else 0)
                (dst/row['file_name']).write_bytes(raw)
                print(json.dumps(row,ensure_ascii=False),file=stream)
        print(dst,count,flush=True)
    shutil.copyfile('LICENSE',out/'LICENSE')
    shutil.copyfile('DATASET.md',out/'README.md')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('fonts',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    export(args.fonts,args.out)
