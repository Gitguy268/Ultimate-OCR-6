"""Private, explicitly approved word crops and local adapter versions on SDrive."""
import argparse
from collections import Counter

import io
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time

import cv2 as cv
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

DRIVE=Path('/Volumes/SDrive')

def features(image):
    gray=np.asarray(image.convert('L'))
    _,mask=cv.threshold(gray,0,255,cv.THRESH_BINARY_INV+cv.THRESH_OTSU)
    x,y,w,h=cv.boundingRect(mask)
    if not w or not h:
        raise ValueError('Empty region')
    return cv.resize(mask[y:y+h,x:x+w],(64,24),interpolation=cv.INTER_AREA).astype('float32')/255

class Profile:
    def __init__(self,name):
        if not re.fullmatch('[a-zA-Z0-9_-]{1,48}',name):
            raise ValueError('Choose a short profile name containing letters, digits, _ or -')
        self.root=DRIVE/'Ultimate-OCR-6/private'/name
        self.check()
        self.root.mkdir(parents=True,mode=0o700,exist_ok=True)
        self.db=sqlite3.connect(self.root/'verified.sqlite3')
        self.db.execute('PRAGMA temp_store=MEMORY')
        self.db.execute('''CREATE TABLE IF NOT EXISTS samples
            (page TEXT, region TEXT, original TEXT, accepted TEXT, png BLOB,
             PRIMARY KEY (page,region))''')
        self.cache=None
        self.adapter=None

    def check(self):
        if not DRIVE.is_mount() or self.root.resolve()!=self.root or not os.access(DRIVE,os.W_OK):
            raise OSError('A writable mounted SDrive is required. No local profile fallback.')
        if shutil.disk_usage(DRIVE).free < 21*1024**3:
            raise OSError('SDrive needs 20 GiB free plus space for this operation')
        if self.root.exists() and any(p.is_symlink() for p in self.root.iterdir()):
            raise OSError('Profile contains a symbolic link')

    def remember(self,page,box,crop,original,accepted):
        self.check()
        if not accepted.strip() or len(accepted)>128 or '\n' in accepted:
            raise ValueError('Approve a single non-empty region')
        features(crop)
        buf=io.BytesIO()
        crop.save(buf,'PNG')
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO samples VALUES(?,?,?,?,?)',
                            (page,str(box),original,accepted,buf.getvalue()))
        self.cache=None

    def summary(self):
        changes=Counter()
        vocab=Counter()
        pages=set()
        for page,raw,accepted in self.db.execute('SELECT page,original,accepted FROM samples'):
            pages.add(page)
            vocab[accepted]+=1
            for op,i,j in Levenshtein.editops(raw,accepted):
                changes[(raw[i] if op!='insert' else '',accepted[j] if op!='delete' else '')]+=1
        return len(pages),vocab,changes

    def suggest(self,crop):
        if self.cache is None:
            self.cache=[(features(Image.open(io.BytesIO(raw))),word) for raw,word in
                        self.db.execute('SELECT png,accepted FROM samples ORDER BY rowid DESC LIMIT 2000')]
        try:
            a=features(crop)
        except ValueError:
            return None
        if self.cache:
            dist,word=min((float(np.mean((a-b)**2)),label) for b,label in self.cache)
            if dist<.035:
                return word
        path=self.root/'adapter.safetensors'
        if path.exists():
            import model
            if self.adapter is None:
                self.adapter=model.load(False)
                model.adapt(self.adapter[0],path)
            return model.generate(*self.adapter,crop,limit=40)

    def rollback(self):
        self.check()
        previous=self.root/'previous.safetensors'
        if not previous.is_file():
            raise ValueError('No previous adapter')
        previous.replace(self.root/'adapter.safetensors')
        self.adapter=None

    def fit(self):
        self.check()
        pages=sorted(r[0] for r in self.db.execute('SELECT DISTINCT page FROM samples'))
        if len(pages)<10:
            raise ValueError('Collect approved regions on at least 10 pages for this experiment')
        import model
        from safetensors.torch import save_file
        torch=model.torch
        torch.manual_seed(311)
        net,proc=model.load(False)
        params=model.adapt(net,rank=8)
        opt=torch.optim.AdamW(params.values(),lr=.0001)
        def loss(raw,label):
            im=Image.open(io.BytesIO(raw)).convert('RGB')
            im.thumbnail((640,180))
            x,y=model.inputs(proc,im,target=label)
            logits=net(**x,use_cache=False,logits_to_keep=y.size(1)+1).logits
            return torch.nn.functional.cross_entropy(logits[0,:-1],y[0])
        def samples(group):
            for page in group:
                yield from self.db.execute('SELECT png,accepted FROM samples WHERE page=?',(page,))
        @torch.no_grad()
        def evaluate():
            return np.mean([loss(raw,label).item() for raw,label in samples(pages[::5])])
        initial=evaluate()
        for raw,label in samples([p for p in pages if p not in pages[::5]]):
            opt.zero_grad()
            loss(raw,label).backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            opt.step()
        final=evaluate()
        if not final<initial:
            raise ValueError('Held-out loss did not improve. Kept the existing profile.')
        self.check()
        current=self.root/'adapter.safetensors'
        tmp=self.root/'candidate.tmp'
        save_file({k:v.detach() for k,v in params.items()},tmp,metadata={'private':'true','created':str(time.time())})
        if current.exists():
            shutil.copyfile(current,self.root/'previous.safetensors')
        tmp.replace(current)
        self.adapter=None
        print(f'Private validation loss {initial:.4f} to {final:.4f}')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('profile')
    parser.add_argument('action',choices=['summary','fit','rollback'])
    args=parser.parse_args()
    p=Profile(args.profile)
    if args.action=='summary':
        pages,vocab,confusions=p.summary()
        print(pages,'pages,',sum(vocab.values()),'samples,',len(confusions),'confusion pairs')
    elif args.action=='fit':
        p.fit()
    else:
        p.rollback()
