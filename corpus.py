"""Deterministic local renderings. Hold out entire font families before rendering."""
import argparse
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path('/System/Library/Fonts/Supplemental')
STYLES = {
    'train': ['Bradley Hand Bold.ttf','Brush Script.ttf','Chalkboard.ttc','Comic Sans MS.ttf',
              'Apple Chancery.ttf','SignPainter.ttc'],
    'val': ['Chalkduster.ttf'],
    'test': ['../Noteworthy.ttc'],
}
PRINT = {'train':'Arial.ttf','val':'Verdana.ttf','test':'Trebuchet MS.ttf'}
TARGETS = dict(nl=6000, en=4000, real=5000, mixed=2000, numbers=2000,
               crossed=1500, damaged=2000, printed=2000, symbols=1500)
CATEGORIES = [k for k,n in TARGETS.items() if k != 'real' for _ in range(n//500)]
random.Random(311).shuffle(CATEGORIES)
FIXES = dict(vandag='vandaag', gistren='gisteren', midag='middag', natuulijk='natuurlijk',
             tomorow='tomorrow', recieve='receive', teh='the', adress='address',
             gebeurdt='gebeurt', spellling='spelling', hebb='heb', kinderenen='kinderen')
NAMES = 'Meike Thijs Noëlle Joris Yara Sem Lotte Noor Samir Zoë Alex Finn Mo Jay Levi'.split()

def phrase(r, group):
    who = r.choice(NAMES)
    when = r.choice('vandaag morgen gistren vandag straks maandag donderdag zondag'.split())
    what = r.choice(['een nieuwe fiets','de prijs','mijn schrift','een groene jas','de sleutel',
                     'ons huiswerk','het schoolboek','een ei','het juiste cijfer','een klein cadeau'])
    n, m = r.randint(1,999), r.randint(1,59)
    date = f'{r.randint(1,28):02}-{r.randint(1,12):02}-202{r.randrange(10)}'
    if group == 'printed':
        return 'nl', f'Factuur  B{n:03}X{m:02}\n{date}\nTotaal  € {n},{m:02}'
    if group == 'numbers':
        return 'und', r.choice([f'{n} + {m} = {n+m}', f'{date}  {n%24:02}:{m:02}',
                                  f'{n}x {m} uur',f'06 {n:04} {m:04}',f'{n}/{m} = {n/m:.2f}'])
    if group == 'symbols':
        return 'und',r.choice([f'{n} ≈ {n//10*10}',f'H₂O + {m} CO₂',f'x² = {n} → x',
                                f'€ {n},{m:02}  21%',f'{m} × {n} ÷ 2',f'✓ {n}  □ {m}'])
    if group == 'mixed':
        return 'nl+en',r.choice([f'{who} speelt level {m} op de server',f'gg {who} ook {m} wins',
             f'Ask {who} about de IJssel', f'@{who}_{n} update de game',f'hey {who} check je mail',
             f'{who} heeft {n} tokens gekregen',f'CloudFox{m} blijft online',f'New high score voor {who}'])
    if group == 'en':
        item = r.choice('book pencil note ticket game order letter invoice homework parcel'.split())
        return 'en',r.choice([f'{who} will recieve the {item}',f'Find teh {item} for {who}',
              f'Please bring my {item} tomorow',f'{who} wrote the wrong adress',f'Check the {item} at {m%12+1}',
              f'We need {m} more pages',f'Email {who}{n}@example.org',f'{who} opened the {item}'])
    if group == 'crossed':
        return 'nl',f'{when} {who} {what}'
    return 'nl',r.choice([f'{who} krijgt {when} {what}', f'wij krijgen {what} van {who}',
           f'{who} heeft {what} geopend',f'natuurlijk heeft {who} ook {what}',f'ik hebb {what} gekregen',
           f'{when} zien wij elkaar bij {who}',f'{who} schrijft {when} over de lente',
           f'wat gebeurdt er {when} met {what}',f'{who} wil natuulijk {what}',
           f'{when} huren wij een huis in wijk {m}',f'die slimme clown kent {who}',
           f'{who} scoort {n} bij vv Groen', f'{when} om {m%12+1} uur naar school'])

@lru_cache(maxsize=128)
def font(path,size):
    return ImageFont.truetype(str(path),size)

@lru_cache(maxsize=12000)
def glyph(f,c):
    mask = f.getmask(c)
    return bool(mask.getbbox()) and bytes(mask) != bytes(f.getmask(chr(0x10ffff)))

def render(seed,split,fonts=FONTS,*,public_fonts=None):
    group = CATEGORIES[seed%len(CATEGORIES)]
    r = random.Random(f'ocr6-{split}-{seed}')
    lang, text = phrase(r,group)
    style = PRINT[split] if group=='printed' else r.choice(STYLES[split])
    size = r.randint(25,34)
    if public_fonts is not None:
        style = {'train': 'STIXTwoText.ttf' if group=='printed' else
                 'STIXTwoMath.otf' if group=='symbols' else 'STIXTwoText-Italic.ttf',
                 'val':'Asana-Math.otf','test':'LibertinusMath-Regular.otf'}[split]
        fonts = public_fonts
        size += 6
    f = font(fonts/style,size)
    if not all(glyph(f,c) for c in set(text) if not c.isspace()):
        if public_fonts is not None:
            raise ValueError(f'Unsupported glyph in {style} for {text}')
        style = '/Library/Fonts/Arial Unicode.ttf'
        f = font(style,size)
        if not all(glyph(f,c) for c in set(text) if not c.isspace()):
            raise ValueError(f'Unsupported glyph in {text}')
    ink = r.choice(['#16356a','#181827','#21664b','#991f36','#656567'])
    margin = 30
    lines = text.splitlines()
    width = max(int(f.getlength(s)) for s in lines)+2*margin
    height = (size+16)*len(lines)+26
    im = Image.new('RGB',(width,height),'#fffdf7')
    d = ImageDraw.Draw(im)
    marks = [ink, f'{size}px']
    if group!='printed' and r.random()<.32:
        for y in range(8,height,22):
            d.line((0,y,width,y),fill='#cbd9ee')
        marks.append('ruled')
        if r.random()<.35:
            for x in range(5,width,22):
                d.line((x,0,x,height),fill='#cbd9ee')
            marks.append('grid')
    stroke = int(r.random()<.12)
    for i,line in enumerate(lines):
        y = 10+i*(size+16)
        x1,y1,x2,y2 = d.textbbox((margin,y),line,font=f,stroke_width=stroke)
        if min(x1,y1,width-x2,height-y2)<2:
            raise ValueError('Clipped label')
        d.text((margin,y),line,font=f,stroke_width=stroke,fill=ink)
    if group=='crossed':
        a = margin+f.getlength(text.split()[0]+' ')
        b = a+f.getlength(text.split()[1])
        d.line((a,(y1+y2)//2,b,(y1+y2)//2-2),fill=ink,width=2)
        marks.append('strike:2')
    if group!='printed':
        slope = r.uniform(-.22,.22)
        im = im.transform(im.size,Image.Transform.AFFINE,(1,slope,-slope*height/2,0,1,0),
                          Image.Resampling.BICUBIC,fillcolor='#fffdf7')
        angle = r.uniform(-4,4)
        im = im.rotate(angle,Image.Resampling.BICUBIC,expand=True,fillcolor='#fffdf7')
        marks.extend([f'slant={slope}',f'angle={angle}'])
    if group=='damaged':
        h,w=im.height,im.width
        shade=np.linspace(1,.48,h)[:,None]+.07*np.sin(np.arange(w)/17)
        noise=np.random.default_rng(seed).normal(0,6,(h,w))
        im=Image.fromarray(np.clip(np.array(im)*shade[:,:,None]+noise[:,:,None],0,255).astype('uint8'))
        marks.extend(['shadow','wrinkle','noise'])
    buf=io.BytesIO()
    quality=r.randint(42,95)
    im.save(buf,'JPEG',quality=quality)
    raw=buf.getvalue()
    corrected='\n'.join(' '.join(FIXES.get(s,s) for s in line.split(' ')) for line in lines)
    source,license='local-render-v1','original text Apache-2.0, local font rendering only'
    if public_fonts is not None:
        source,license='open-render-v1','Apache-2.0'
    return raw,dict(source=source,license=license,
                    writer=Path(style).stem,page=f'{split}-{seed}',language=lang,category=group,
                    split=split,transforms=marks+[f'stroke={stroke}',f'jpeg={quality}'],text=text,
                    corrected=corrected,sha256=hashlib.sha256(raw).hexdigest())

def generate(folder,n):
    writers={}
    seen=set()
    for split,count in [('val',42),('test',42),('train',n)]:
        target=folder/split
        target.mkdir(parents=True,exist_ok=False)
        with (folder/f'{split}.jsonl').open('x') as out:
            i=0
            for index in range(count):
                while True:
                    raw,row=render(i,split)
                    i+=1
                    if row['text'] not in seen and writers.get(row['writer'],split)==split:
                        break
                seen.add(row['text'])
                writers[row['writer']]=split
                path=target/f'{index}.jpg'
                path.write_bytes(raw)
                row['image']=str(path.relative_to(folder))
                print(json.dumps(row,ensure_ascii=False),file=out)
        print(split,count,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('data/pilot'))
    p.add_argument('--count',type=int,default=2000)
    args=p.parse_args()
    generate(args.out,args.count)
