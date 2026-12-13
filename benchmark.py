"""Use the same held-out pixels for every candidate. Only aggregate private results."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import resource
import sys
import time

from PIL import Image
from rapidfuzz.distance import Levenshtein
from ocr import llama, EXTRACT

DRIVE=Path('/Volumes/SDrive')
BASES={
    'v4':DRIVE/'Ultimate-ocr-v4/build/stage/Ultimate-OCR-4-GGUF',
    'v5':DRIVE/'Ultimate-OCR-5/build/Ultimate-OCR-5',
    'v5-auto':DRIVE/'Ultimate-OCR-5/build/Ultimate-OCR-5-Autocorrect',
    'vision':DRIVE/'Ultimate-OCR-5/vision',
}
def measure(ref,pred,original=None):
    numbers=lambda x: re.findall(r'\d+(?:[.,:/-]\d+)*',x)
    a,b=numbers(ref),numbers(pred)
    lines=Levenshtein.editops(ref.splitlines(),pred.splitlines())
    return Counter(chars=len(ref),char_errors=Levenshtein.distance(ref,pred),
                   words=len(ref.split()),word_errors=Levenshtein.distance(ref.split(),pred.split()),
                   numeric_total=max(len(a),len(b)),numeric_errors=Levenshtein.distance(a,b),
                   lines=len(ref.splitlines()),missing=sum(o.tag=='delete' for o in lines),
                   extra=sum(o.tag=='insert' for o in lines),
                   unnecessary_edits=int(original==ref and pred!=ref),samples=1)

def summarize(total):
    return dict(total,cer=total['char_errors']/max(1,total['chars']),
                wer=total['word_errors']/max(1,total['words']),
                numeric_accuracy=1-total['numeric_errors']/total['numeric_total'] if total['numeric_total'] else None)

def read_model(candidate):
    folder=BASES.get(candidate,Path(candidate))
    if (folder/'config.json').is_file() and not list(folder.glob('*.gguf')):
        import torch
        from transformers import AutoProcessor,AutoModelForImageTextToText,VisionEncoderDecoderModel
        cfg=json.loads((folder/'config.json').read_text())
        proc=AutoProcessor.from_pretrained(folder,local_files_only=True)
        trocr=cfg['model_type']=='vision-encoder-decoder'
        cls=VisionEncoderDecoderModel if trocr else AutoModelForImageTextToText
        net=cls.from_pretrained(folder,local_files_only=True,dtype=torch.float32).eval()
        @torch.inference_mode()
        def local(im):
            if trocr:
                x=proc(images=im,return_tensors='pt')
            else:
                msg=[dict(role='user',content=[dict(type='image',image=im),dict(type='text',text=EXTRACT)])]
                x=proc.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
            ids=net.generate(**x,max_new_tokens=180,do_sample=False)
            offset=0 if net.config.is_encoder_decoder else x['input_ids'].size(1)
            return proc.decode(ids[0,offset:],skip_special_tokens=True).strip()
        return local
    if folder.suffix=='.safetensors':
        from specialist import Specialist
        net=Specialist.restore(folder)
        return lambda im:net.read(im)[0]
    if (folder/'adapter.safetensors').exists():
        from model import load,adapt,generate
        net,proc=load('Autocorrect' in folder.name)
        adapt(net,folder/'adapter.safetensors')
        return lambda im:generate(net,proc,im,limit=180)
    if folder.is_file():
        model=folder
        proj=folder.parent/'mmproj.gguf'
    elif candidate=='vision':
        model=next(folder.glob('VisionPsy*.gguf'))
        proj=next(folder.glob('mmproj*.gguf'))
    else:
        model=next(folder.glob('*Q5_K_M.gguf'))
        proj=folder/'mmproj.gguf'
    return lambda im:llama(im,model,proj,EXTRACT,180)

def cases(root):
    rows=[json.loads(line) for line in (root/'test.jsonl').read_text().splitlines()]
    def get(row):
        path=root/row['image']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Test image changed')
        return Image.open(path).convert('RGB')
    for s in [3,0,2,10,15,6,26,25, *[i for i in range(len(rows)) if i not in (3,0,2,10,15,6,26,25)]]:
        r=rows[s]
        yield r['category'],get(r),r['text'],r['corrected']
    for group,n in [('paragraph',4),('page',10)]:
        batch=[r for r in rows if r['category']!='printed'][:n]
        imgs=[get(r) for r in batch]
        im=Image.new('RGB',(max(i.width for i in imgs),sum(i.height for i in imgs)),'white')
        y=0
        for img in imgs:
            im.paste(img,(0,y))
            y+=img.height
        yield group,im,*['\n'.join(r[key] for r in batch) for key in ('text','corrected')]

def peak():
    return max(resource.getrusage(w).ru_maxrss for w in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN])/(1024**2 if sys.platform=='darwin' else 1024)

def run(args):
    reader=read_model(args.reader)
    by_group=defaultdict(Counter)
    results=[]
    from challenge import cases as challenge, digits
    samples=digits() if args.digits else challenge() if args.challenge else cases(args.data)
    for group,im,text,corrected in samples:
        if args.composites and group not in ('paragraph','page'):
            continue
        t=time.monotonic()
        pred=reader(im)
        ref=corrected if args.auto else text
        metrics=measure(ref,pred,text)
        metrics['seconds']=time.monotonic()-t
        by_group[group].update(metrics)
        by_group['all'].update(metrics)
        results.append(dict(category=group,sha256=hashlib.sha256(im.tobytes()).hexdigest(),
                            reference=ref,prediction=pred,**metrics))
        print(len(results),group,metrics['char_errors'],round(metrics['seconds'],2),file=sys.stderr,flush=True)
        if args.limit and len(results)>=args.limit:
            break
    return dict(reader=Path(args.reader).name,autocorrect=args.auto,peak_process_mib=peak(),
                groups={k:summarize(v) for k,v in by_group.items()},rows=results)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reader')
    p.add_argument('--auto',action='store_true')
    suite=p.add_mutually_exclusive_group()
    suite.add_argument('--challenge',action='store_true')
    suite.add_argument('--digits',action='store_true')
    p.add_argument('--composites',action='store_true')
    p.add_argument('--limit',type=int)
    p.add_argument('--data',type=Path,default=Path('data/pilot'))
    print(json.dumps(run(p.parse_args()),ensure_ascii=False,indent=2))
