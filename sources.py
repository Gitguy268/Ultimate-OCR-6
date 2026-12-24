"""Generate PenGPT candidates locally or check a reviewed transcription manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image,ImageDraw

from corpus import phrase

def candidate(pen,model,text,writer,seed):
    words=model.write(text,writer,temperature=.25,seed=seed)
    if len(words)!=len(text.split()) or any(len(w)<2 for w in words):
        raise ValueError('Missing word')
    placed=pen.layout(words,line_width=float('inf'))
    pts=np.concatenate(placed)[:,:2]
    size=np.ceil(np.ptp(pts,axis=0)*210+30).astype(int)
    if min(size)<32 or max(size)>5000:
        raise ValueError('Unexpected stroke extent')
    im=Image.new('RGB',tuple(size),'white')
    d=ImageDraw.Draw(im)
    for word in placed:
        xy=(word[:,:2]-pts.min(0))*210+15
        for start,end in pen.strokes(word):
            coords=[tuple(p) for p in xy[start:end]]
            if len(coords)==1:
                d.point(coords[0],fill='#182959')
            elif coords:
                d.line(coords,width=3,fill='#182959',joint='curve')
    return im

def pen_candidates(args):
    import pen
    if not args.weights.is_file():
        raise FileNotFoundError('Provide a local hand.npz')
    net=pen.Pen(str(args.weights))
    digest=hashlib.sha256(args.weights.read_bytes()).hexdigest()
    writers=list(net.writers)
    random.Random(311).shuffle(writers)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'candidates.jsonl').open('x') as out:
        for i in range(args.count):
            writer=writers[i%len(writers)]
            split=['test','val'][i%len(writers)] if i%len(writers)<2 else 'train'
            lang,text=phrase(random.Random(30000+i),['nl','nl','en','mixed','numbers'][i%5])
            try:
                im=candidate(pen,net,text,writer,i)
            except ValueError:
                continue
            path=args.out/f'{i}.png'
            im.save(path)
            row=dict(source='PenGPT',license='pending review',writer=writer,page=f'pen-{i}',text=text,
                     language=lang,split=split,image=path.name,category='synthetic',verified=False,
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(),transforms=[f'seed={i}',digest])
            print(json.dumps(row,ensure_ascii=False),file=out)

def approved(row):
    if row.get('verified') is not True or row.get('training_rights_verified') is not True:
        return False
    if row.get('source') not in ('GNHK','CATMuS Modern','PenGPT','Dutch collection','LvW-Handwriting'):
        return False
    if row.get('source')=='CATMuS Modern' and row.get('writing_type')!='handwritten':
        return False
    if row.get('language') not in ('en','nl','nl+en','eng','nld'):
        return False
    if row.get('license') not in ('CC-BY-4.0','CC0-1.0','Apache-2.0'):
        return False
    if not all(row.get(k) for k in ('writer','page','attribution','text','image','sha256','origin')):
        return False
    if row.get('teacher') and row.get('teacher')!=row['text']:
        return False
    return isinstance(row.get('transforms'),list) and row.get('split') in ('train','val','test')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path)
    p.add_argument('--out',type=Path,default=Path('data/pen'))
    p.add_argument('--count',type=int,default=64)
    pen_candidates(p.parse_args())
