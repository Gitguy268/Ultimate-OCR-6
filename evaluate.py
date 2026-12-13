"""Small deterministic prompt regression test. Inputs do not contain personal data."""
import argparse, json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from rapidfuzz.distance import Levenshtein
from ocr import llama

def fixtures(font):
    for lines in [
        ['Pakbon Z908','Aantal 6','Prijs € 19,54','Blad 2 van 3'],
        ['Archive','Box: 53-E','24 May 2025','Check receipt'],
        ['Café Tulip','2 x espresso','7,50 EUR','Merci !'],
        ['Museum Nord','Kast B / 14','Zaal 7','09:00 - 17:00']]:
        im=Image.new('RGB',(320,192),'white')
        d=ImageDraw.Draw(im)
        for i,s in enumerate(lines):
            d.text((12,8+44*i),s,font=font,fill='black')
        yield im,'\n'.join(lines)

def evaluate(folder,font):
    gguf=next(folder.glob('*Q5_K_M.gguf'))
    errors,total=0,0
    results=[]
    for im,ref in fixtures(font):
        txt=llama(im,gguf,folder/'mmproj.gguf','What is in this picture?',128)
        a,b=' '.join(ref.split()),' '.join(txt.split())
        errors+=Levenshtein.distance(a,b)
        total+=len(a)
        results.append(dict(reference=ref,prediction=txt))
    return dict(model=gguf.name,errors=errors,characters=total,cer=errors/total,rows=results)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--font',default='/System/Library/Fonts/Supplemental/Trebuchet MS.ttf')
    args=p.parse_args()
    print(json.dumps(evaluate(args.folder,ImageFont.truetype(args.font,23)),indent=2,ensure_ascii=False))
