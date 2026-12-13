"""Measure a development page in memory. Persist neither the text nor the image."""
import argparse
import json
from pathlib import Path
import time

from PIL import Image,ImageOps

from benchmark import measure,peak,summarize
from handwriting import compare
import model

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('page',type=Path)
    p.add_argument('reference',type=Path)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--mode',choices=['fast','balanced','accurate'],default='balanced')
    args=p.parse_args()
    im=ImageOps.exif_transpose(Image.open(args.page)).convert('RGB')
    ref=args.reference.read_text().strip()
    t=time.monotonic()
    net,proc=model.load(False,str(args.folder))
    def reader(crop):
        # Feed native crops to the in-memory processor. Keep decoder sequences bounded.
        limit=768 if crop.height>500 else 160 if crop.width>900 else 40
        return model.generate(net,proc,crop,limit=limit)
    result=compare(im,reader,args.mode)
    print(json.dumps(dict(**summarize(measure(ref,result.text.strip())),mode=args.mode,
                         peak_process_mib=peak(),seconds=time.monotonic()-t)))
