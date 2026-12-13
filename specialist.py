"""Experimental, independent visual character recognizer with CTC decoding."""
import argparse
import json
import hashlib
import random
from pathlib import Path
import time

import numpy as np
from PIL import Image,ImageOps
from safetensors.torch import load_file,save_file
import torch
from torch import nn
from rapidfuzz.distance import Levenshtein

ALPHABET=''.join(chr(i) for i in range(32,127))+''.join(chr(i) for i in range(161,256))+'€₀₁₂₃₄₅₆₇₈₉≈≠≤≥→←↔√∑∞✓☐☑□•–—‘’“”…'
WIDTH=512

def tensor(image):
    mono=ImageOps.autocontrast(image.convert('L'))
    w=min(WIDTH,max(24,round(56*mono.width/mono.height)))
    pixels=np.array(mono.resize((w,40),Image.Resampling.LANCZOS))
    return torch.from_numpy(np.pad(1-pixels.astype('float32')/255,((0,0),(0,WIDTH-w))))[None],(w+3)//4

def decode(logits):
    probs,indices=logits.softmax(-1).topk(3)
    result=[]
    prev=0
    scores=[]
    choices=[]
    for ids,ps in zip(indices.tolist(),probs.tolist()):
        if ids[0] and ids[0]!=prev:
            result.append(ALPHABET[ids[0]-1])
            scores.append(ps[0])
            choices.append([(ALPHABET[c-1],p) for c,p in zip(ids,ps) if c])
        prev=ids[0]
    return ''.join(result),float(np.mean(scores)) if scores else 0.,choices

class Specialist(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        channels=1
        for n,stride in [(48,2),(96,2),(192,(2,1)),(320,(2,1))]:
            layers.extend([nn.Conv2d(channels,n,3,stride,1),nn.BatchNorm2d(n),nn.GELU()])
            channels=n
        self.visual=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((1,None)))
        self.embed=nn.Linear(320,704)
        self.position=nn.Parameter(torch.randn(1,WIDTH//4,704)*.02)
        self.layers=nn.Sequential(*[nn.TransformerEncoderLayer(
            704,11,2816,batch_first=True,dropout=.05,norm_first=True) for _ in range(5)])
        self.head=nn.Sequential(nn.LayerNorm(704),nn.Linear(704,len(ALPHABET)+1))

    def forward(self,x):
        features=self.visual(x).squeeze(2).transpose(1,2)
        return self.head(self.layers(self.embed(features)+self.position[:,:features.size(1)]))

    @classmethod
    def restore(cls,path):
        net=cls()
        net.load_state_dict(load_file(path))
        return net.eval()

    @torch.inference_mode()
    def read(self,im):
        x,n=tensor(im)
        return decode(self(x[None,:,:,:4*n])[0])

def batch(rows):
    xs=[]
    labels=[]
    for path,row in rows:
        with Image.open(path) as im:
            x,n=tensor(im)
        label=[ALPHABET.index(c)+1 for c in row['text']]
        needed=len(label)+sum(a==b for a,b in zip(label,label[1:]))
        if n<needed:
            raise ValueError(f'Insufficient CTC steps for {path.name}')
        xs.append((x,n))
        labels.append(label)
    images,lengths=zip(*xs)
    return torch.stack(images)[:,:,:,:4*max(lengths)],torch.tensor(lengths),labels

def train(args):
    from train import examples,reserve
    torch.set_num_threads(4)
    torch.manual_seed(311)
    data=examples(args.data)
    rows=[r for r in data['train'] if '\n' not in r[1]['text']][:args.count]
    samples=len(rows)
    order=random.Random(311)
    for _ in range(1,args.epochs):
        epoch=rows[:samples]
        order.shuffle(epoch)
        rows.extend(epoch)
    digest=hashlib.sha256(''.join(r['sha256']+r['text'] for path,r in rows[:samples]).encode()).hexdigest()
    val=[r for r in data['val'] if '\n' not in r[1]['text']]
    net=Specialist()
    count=sum(p.numel() for p in net.parameters())
    assert 30e6<=count<=80e6
    opt=torch.optim.AdamW(net.parameters(),lr=.0001)
    criterion=nn.CTCLoss()
    start=time.monotonic()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    checkpoints=sorted(out.glob('step-*.pt'))
    history=[]
    offset=0
    if checkpoints:
        state=torch.load(checkpoints[-1],weights_only=True)
        if state.get('digest',digest)!=digest:
            raise ValueError('Resume data has changed')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        history=state['history']
        offset=history[-1]['examples']
        torch.set_rng_state(state['rng'])
        start-=history[-1]['seconds']
        del state
    for i in range(offset,len(rows),8):
        net.train()
        data_batch=rows[i:i+8]
        x,lens,targets=batch(data_batch)
        opt.zero_grad()
        logp=net(x).log_softmax(-1).transpose(0,1)
        loss=criterion(logp,torch.tensor(sum(targets,[])),lens,torch.tensor(list(map(len,targets))))
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        n=i+len(data_batch)
        if n//256==i//256 and n!=len(rows) and n!=32:
            continue
        reserve(out)
        net.eval()
        errors=sum(Levenshtein.distance(net.read(Image.open(path))[0],r['text']) for path,r in val)
        cer=errors/sum(len(r['text']) for _,r in val)
        if not history or cer<min(x['cer'] for x in history):
            save_file(net.state_dict(),out/'best.tmp')
            (out/'best.tmp').replace(out/'specialist.safetensors')
        history.append(dict(examples=n,loss=loss.item(),cer=cer,seconds=time.monotonic()-start))
        print(count,history[-1],flush=True)
        tmp=out/'checkpoint.tmp'
        torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),history=history,rng=torch.get_rng_state(),digest=digest),tmp)
        tmp.replace(out/f'step-{n:06}.pt')
        for old in sorted(out.glob('step-*.pt'))[:-3]:
            old.unlink()
        (out/'training.json').write_text(json.dumps(history,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=2000)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--data',type=Path,default=Path('data/pilot'))
    p.add_argument('--out',type=Path,default=Path('runs/ctc'))
    train(p.parse_args())
