"""Resumable single-model adapter experiment. Never selects weights on test examples."""
import argparse
import hashlib
import json
import math
import resource
import shutil
import time
from pathlib import Path

from PIL import Image
from safetensors.torch import save_file
from sources import approved
from corpus import render
from model import EXTRACT, adapt, inputs, load, name, torch

def examples(folder):
    owners={}
    sets={}
    for split in ['train','val','test']:
        rows=[]
        for line in (folder/f'{split}.jsonl').read_text().splitlines():
            row=json.loads(line)
            if row['source']=='local-render-v1':
                seed=int(row['page'].removeprefix(split+'-'))
                _,expected=render(seed,split)
                if any(row.get(k)!=v for k,v in expected.items()):
                    raise ValueError('Synthetic label, metadata or raster mismatch')
            if row['split']!=split or (row['source']!='local-render-v1' and not approved(row)):
                raise ValueError('Unverified source or split')
            for key in ['writer','page','sha256','text']:
                if owners.setdefault((key,row[key]),split)!=split:
                    raise ValueError(f'Leaked {key} across splits')
            path=(folder/row['image']).resolve(strict=True)
            if path.is_relative_to('/Volumes/SDrive/Ultimate-OCR-6/private') or row.get('private'):
                raise ValueError('Private data is ineligible')
            if not path.is_relative_to(folder.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('Image integrity error')
            row.setdefault('corrected',row['text'])
            rows.append((path,row))
        sets[split]=rows
    return sets

def pack(rows,ac):
    images=[]
    for path,row in rows:
        with Image.open(path) as src:
            im=src.convert('RGB')
            im.thumbnail((416,128 if row['category']=='printed' else 56),Image.Resampling.LANCZOS)
            images.append(im)
    im=Image.new('RGB',(max(i.width for i in images),sum(i.height for i in images)),'white')
    top=0
    for img in images:
        im.paste(img,(0,top))
        top+=img.height
    return im,'\n'.join(row['corrected' if ac else 'text'] for _,row in rows)

def reserve(folder):
    free=shutil.disk_usage(folder).free
    if free < (20 if folder.resolve().is_relative_to('/Volumes/SDrive') else 3)*1024**3 + 512*1024**2:
        raise OSError('Insufficient free space for checkpoint')

def train(args,ac):
    torch.manual_seed(311)
    data=examples(args.data)
    rows=data['train'][:args.count]
    if not rows or len(rows)!=args.count or args.count>2000:
        raise ValueError('Pilot requires 1–2000 available samples')
    key=name(ac)
    out=args.out/key
    out.mkdir(parents=True,exist_ok=True)
    reserve(out)
    net,proc=load(ac)
    params=adapt(net,rank=args.rank,vision=args.vision)
    opt=torch.optim.AdamW(params.values(),lr=0.00015)
    config=dict(model=key,rank=args.rank,vision=args.vision,accum=args.accum,
                dataset=hashlib.sha256(b''.join((args.data/f'{s}.jsonl').read_bytes() for s in ('train','val','test'))).hexdigest(),
                parameters=sum(v.numel() for v in params.values()))
    def loss(batch):
        im,text=pack(batch,ac)
        x,y=inputs(proc,im,EXTRACT,text)
        logits=net(**x,use_cache=False,logits_to_keep=y.size(1)+1).logits
        return torch.nn.functional.cross_entropy(logits[0,:-1],y[0])
    @torch.no_grad()
    def evaluate():
        val=data['val'][:16]
        return sum(loss(val[i:i+4]).item() for i in range(0,len(val),4))/math.ceil(len(val)/4)
    start=0
    elapsed=0
    logs=[]
    last=sorted(out.glob('step-*.pt'))
    if last:
        state=torch.load(last[-1],weights_only=True,map_location='cpu')
        if config!=state['config']:
            raise ValueError('Incompatible resume. Choose a new run directory.')
        with torch.no_grad():
            for k,v in params.items():
                v.copy_(state['params'][k])
        opt.load_state_dict(state['optimizer'])
        logs=state['history']
        start=logs[-1]['examples']
        elapsed=logs[-1]['seconds']
    else:
        logs=[dict(examples=0,validation_loss=evaluate(),seconds=0)]
    print(key,logs[-1],flush=True)
    clock=time.monotonic()-elapsed
    step=4*args.accum
    for i in range(start,len(rows),step):
        batch=rows[i:i+step]
        opt.zero_grad()
        for j in range(0,len(batch),4):
            value=loss(batch[j:j+4])
            (value/math.ceil(len(batch)/4)).backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        opt.step()
        n=i+len(batch)
        print(key,n,round(value.item(),4),round(time.monotonic()-clock,2),flush=True)
        if n%128 and n!=len(rows) and n!=32:
            continue
        reserve(out)
        val=evaluate()
        if not math.isfinite(val):
            raise ValueError('Invalid validation loss')
        record=dict(examples=n,validation_loss=val,seconds=time.monotonic()-clock,
                    peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        best=val<min(r['validation_loss'] for r in logs)
        logs.append(record)
        print(record,flush=True)
        weights={k:v.detach() for k,v in params.items()}
        tmp=out/'checkpoint.tmp'
        torch.save(dict(config=config,params=weights,optimizer=opt.state_dict(),history=logs),tmp)
        tmp.replace(out/f'step-{n:06}.pt')
        for path in sorted(out.glob('step-*.pt'))[:-3]:
            path.unlink()
        if best:
            save_file(weights,tmp,metadata={'model':key,'examples':str(n)})
            tmp.replace(out/'adapter.safetensors')
        tmp.write_text(json.dumps(dict(**config,history=logs),indent=2)+'\n')
        tmp.replace(out/'training.json')
    return min(r['validation_loss'] for r in logs)<logs[0]['validation_loss']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/pilot'))
    p.add_argument('--out',type=Path,default=Path('runs/pilot'))
    p.add_argument('--rank',type=int,choices=[8,16],default=8)
    p.add_argument('--vision',action='store_true')
    p.add_argument('--accum',type=int,choices=[1,2,4,8],default=2)
    p.add_argument('--count',type=int,default=2000)
    p.add_argument('--only',choices=['raw','auto'])
    args=p.parse_args()
    for ac in (False,True):
        if not args.only or args.only==('auto' if ac else 'raw'):
            train(args,ac)
