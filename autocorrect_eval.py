"""Rescore aligned raw GGUF reads against the corrected target and audit guard decisions."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from benchmark import cases,measure,summarize
from ocr import guard_rewrite

def score(literal,auto,examples):
    rows=[]
    total=Counter()
    guarded=Counter()
    for a,b,(_,im,source,target) in zip(literal['rows'],auto['rows'],examples):
        digest=hashlib.sha256(im.tobytes()).hexdigest()
        if not (a['sha256']==b['sha256']==digest and source==a['reference']==b['reference']):
            raise ValueError('Mismatched benchmark images or references')
        prediction=b['prediction']
        accepted,review=guard_rewrite(a['prediction'],prediction)
        total.update(measure(target,prediction,source))
        guarded.update(measure(target,accepted,source))
        rows.append(dict(target=target,literal=a['prediction'],raw=prediction,
                         accepted=accepted,rejected=bool(review) and accepted!=prediction))
    if not rows or len(rows)!=len(examples) or len(rows)!=len(literal['rows']) or len(rows)!=len(auto['rows']):
        raise ValueError('Incomplete benchmark pair')
    return dict(raw=summarize(total),guarded=summarize(guarded),rows=rows)

if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('benchmarks')
    def data(name):
        source=Path('benchmarks') if name.startswith('v5') and folder.name=='pilot' else folder
        return json.loads((source/f'{name}.json').read_text())
    pairs=[('v5','v5-auto')]+[(f'Ultimate-OCR-6-{q}',f'Ultimate-OCR-6-Autocorrect-{q}') for q in ('Q5_K_M','Q8_0')]
    if folder.name=='challenge':
        from challenge import cases
        examples=list(cases())
    else:
        examples=list(cases(Path('data/pilot')))[:8]
    results={name:score(data(base),data(name),examples) for base,name in pairs}
    print(json.dumps(results,indent=2,ensure_ascii=False))
