"""Train a pair directly on Xiaomi-OCR-0 with mixed note and receipt prompts."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

from PIL import Image, ImageDraw
from safetensors.torch import save_file

from corpus import FIXES, FONTS, STYLES, font, phrase
from model import EXTRACT, QUESTION, adapt, inputs, load, name, torch
from train import reserve

BASE_SHA = 'd4551e9f6127ac9e35cff7b4f7a72a90410e03e6c8676a36f0e2b7eaeb5d5348'

def sample(seed, split, auto):
    rng = random.Random(f'notes-{split}-{seed}')
    printed = seed % 3 == 0
    if printed:
        face = rng.choice(['Arial.ttf', 'Arial Bold.ttf', 'Times New Roman.ttf']) if split == 'train' else 'Verdana.ttf'
        lines = [rng.choice(['Receipt', 'Pakbon', 'Bestelling', 'Ticket'])+' '+str(rng.randrange(100,9999)),
                 'Ref. '+''.join(rng.choices('ABCDEFGHKLPRTUWXYZ0123456789', k=7)),
                 f'{rng.randrange(1,29):02}-{rng.randrange(1,13):02}-2026',
                 rng.choice(['Prijs', 'Total', 'Bedrag'])+f' € {rng.randrange(1,999)},{rng.randrange(100):02}']
    else:
        face = rng.choice(STYLES[split])
        lines = [phrase(rng, rng.choice(['nl','nl','en','mixed','numbers']))[1] for _ in range(rng.randint(2,5))]
    f = font(FONTS/face, rng.randint(18,23) if printed else rng.randint(22,28))
    width = max(272, int(max(f.getlength(s) for s in lines))+52)
    im = Image.new('RGB', (width, 46*len(lines)+20), rng.choice(['white','#fffdf4','#f2f7ff']))
    draw = ImageDraw.Draw(im)
    ink = rng.choice(['#1a2355','#151518','#343755'])
    erase = rng.randrange(len(lines)) if not printed and seed%2 else -1
    for i, line in enumerate(lines):
        x,y = 20, 10+46*i
        draw.text((x,y), line, font=f, fill=ink)
        words = line.split(' ')
        if i == erase:
            index = rng.choice([j for j,w in enumerate(words) if w])
            left = x + round(f.getlength(' '.join(words[:index])+(' ' if index else '')))
            right = left + round(f.getlength(words[index]))
            _,top,_,bottom = draw.textbbox((left,y), words[index], font=f)
            points = [(rng.randint(left-2,right+2),rng.randint(top-3,bottom+3)) for _ in range(24)]
            draw.line(points, fill=ink, width=rng.randint(2,4))
            words[index] = '[doorgehaald]'
        lines[i] = ' '.join(FIXES.get(w,w) if auto else w for w in words)
    if not printed:
        im = im.rotate(rng.uniform(-2,2),Image.Resampling.BICUBIC,expand=True,fillcolor='white')
    return im, QUESTION if printed else EXTRACT, '\n'.join(lines)

def spelling(seed, split):
    rng = random.Random(f'spell-{split}-{seed}')
    face = font(FONTS/rng.choice(STYLES[split]),rng.randint(23,32))
    examples = ['Kom vandag langs', 'Was het gistren druk', 'Een fijne midag',
                'Zij wil natuulijk mee', 'See you tomorow', 'We recieve mail',
                'Read teh report', 'Your new adress', 'Wat gebeurdt hier',
                'Try spellling it', 'Ik hebb tijd', 'De kinderenen spelen']
    person = rng.choice(['Omar','Mia','Lea','Jules','Lou','Kai','Ines'])
    lines = [rng.choice([person+', ', '', '... '])+line+rng.choice(['.', '!', '?'])
             for line in rng.sample(examples,3)]
    code = rng.choice(list(FIXES))
    lines.insert(rng.randrange(4),rng.choice(['@'+code,'ID-'+code,code+'@example.org'])+' '+str(seed))
    width = max(round(face.getlength(line)) for line in lines)+64
    im = Image.new('RGB',(width,234),'#fffdf7')
    ImageDraw.Draw(im).multiline_text((20,12),'\n'.join(lines),font=face,fill='#17284a',spacing=12)
    target = []
    for line in lines:
        words = line[:-1].split(' ')
        target.append(' '.join(FIXES.get(w,w) for w in words)+line[-1])
    return im, EXTRACT, '\n'.join(target)

def train(base, out, auto, device):
    with (base/'model.safetensors').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != BASE_SHA:
            raise ValueError('Expected Xiaomi-OCR-0 at bbd8cf8')
    torch.manual_seed(311)
    out = out/name(auto)
    out.mkdir(parents=True, exist_ok=False)
    reserve(out)
    net,proc = load(auto,str(base))
    params = adapt(net,rank=16)
    net.to(device)
    opt = torch.optim.AdamW(params.values(),lr=.00045)
    def loss(seed,split):
        example = spelling(seed,split) if auto and seed > 96 and seed%5 else sample(seed,split,auto)
        x,y = inputs(proc,*example)
        logits = net(**x.to(device),use_cache=False,logits_to_keep=y.size(1)+1).logits
        return torch.nn.functional.cross_entropy(logits[0,:-1],y[0].to(device))
    start = time.monotonic()
    history = []
    best = float('inf')
    validation = list(range(9))
    if auto:
        validation.extend(range(201,213))
    for step in range(193 if auto else 97):
        if step:
            if step == 97:
                opt.param_groups[0]['lr'] = .00022
            opt.zero_grad()
            value = loss(step,'train')
            value.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            opt.step()
            if step%8 == 0:
                print(step, value.item(), round(time.monotonic()-start,1),flush=True)
        if step%32 or auto and step in (32,64):
            continue
        with torch.no_grad():
            val = sum(loss(i,'val').item() for i in validation)/len(validation)
        if not math.isfinite(val):
            raise ValueError('Invalid validation loss')
        history.append(dict(examples=step,validation_loss=val,seconds=time.monotonic()-start))
        print(name(auto),history[-1],flush=True)
        if step and val < best:
            save_file({k:v.detach().cpu() for k,v in params.items()},out/'adapter.safetensors',
                      metadata={'model':name(auto),'examples':str(step),'base_sha256':BASE_SHA})
        best = min(val,best)
        record = dict(model=name(auto),base_model='xiaomi-research/Xiaomi-OCR-0',base_sha256=BASE_SHA,
                      rank=16,parameters=sum(p.numel() for p in params.values()),history=history)
        (out/'training.json').write_text(json.dumps(record,indent=2)+'\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--auto',action='store_true')
    p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    args = p.parse_args()
    train(args.base,args.out,args.auto,args.device)
