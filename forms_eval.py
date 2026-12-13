"""Aggregate-only regression on six selected handwritten FUNSD test fields."""
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
from collections import Counter
from PIL import Image,ImageOps
from benchmark import measure,peak,read_model,summarize

# Page index, annotation range, crop in original pixels. Avoid neighbouring print.
FIELDS = [
    (2,41,42,(436,305,564,341)),
    (16,25,28,(542,62,653,87)),
    (23,10,11,(539,817,612,857)),
    (38,64,67,(97,701,194,736)),
    (38,67,70,(87,785,196,823)),
    (44,39,40,(522,625,625,663)),
]
def cases(path):
    import pyarrow.parquet as pq
    if hashlib.sha256(path.read_bytes()).hexdigest()!='268d70be5399a5f5066b3cf6e47f2952f6ebc104fed453f8497564ecc07bb055':
        raise ValueError('Expected nielsr/funsd test parquet at revision 7e7eee')
    table=pq.read_table(path)
    for page,start,end,box in FIELDS:
        row=table.slice(page,1).to_pylist()[0]
        with Image.open(io.BytesIO(row['image']['bytes'])) as im:
            region=im.convert('RGB').crop(box)
        yield ImageOps.expand(region.resize((region.width*3,region.height*3)),20,'white'),''.join(row['words'][start:end])

def normalize(s):
    return re.sub('[^0-9a-z/]','',s.lower())

def run(path,reader):
    read=read_model(reader)
    totals=Counter()
    for im,ref in cases(path):
        start=time.monotonic()
        pred=read(im)
        metrics=measure(normalize(ref),normalize(pred))
        totals.update(metrics)
        totals['seconds']+=time.monotonic()-start
        totals['exact']+=int(not metrics['char_errors'])
    return dict(reader=Path(reader).name,peak_process_mib=peak(),**summarize(totals))

if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2))
