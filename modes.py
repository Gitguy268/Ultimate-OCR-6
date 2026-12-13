"""Measure each mode in a fresh process for comparable peak memory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from benchmark import cases,measure,peak,summarize
from ocr import Reader,handwriting

def run(mode):
    group,im,ref,_=next(row for row in cases(Path('data/pilot')) if row[0]=='numbers')
    args=argparse.Namespace(mode=mode,profile=None,vocabulary=None,rotate=None,specialist=None)
    start=time.monotonic()
    result=handwriting(im,Reader(),args)
    return dict(mode=mode,group=group,seconds=time.monotonic()-start,peak_process_mib=peak(),
                prediction=result.text,**summarize(measure(ref,result.text)))

if __name__=='__main__':
    if len(sys.argv)>1:
        print(json.dumps(run(sys.argv[1])))
    else:
        results=[]
        for mode in ('fast','balanced','accurate','maximum'):
            result=json.loads(subprocess.check_output([sys.executable,__file__,mode]))
            results.append(result)
            print(result,file=sys.stderr,flush=True)
        print(json.dumps(results,indent=2))
