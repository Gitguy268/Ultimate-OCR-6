"""Conservative spatial comparison of handwriting readings."""
from collections import Counter
from dataclasses import dataclass, field
import re
from PIL import Image,ImageOps
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from layout import Page

@dataclass
class Reading:
    line:int
    start:int
    end:int
    text:str
    box:tuple
    score:float
    alternatives:list=field(default_factory=list)
    flags:list=field(default_factory=list)

@dataclass
class Result:
    text:str
    words:list
    notes:list

    def review(self):
        rows=list(self.notes)
        for word in self.words:
            if word.score>=.90 and not word.flags:
                continue
            reason=', '.join(word.flags or ['verify'])
            options=' / '.join(word.alternatives) or '—'
            rows.append(f'Line {word.line} · {word.text} · alternatives {options} · {word.score:.0%} · {reason}')
        return rows

def aligned(original,other):
    """Align insertions and deletions without shifting every later box."""
    result=[None]*len(original)
    for tag,a,b,c,d in Levenshtein.opcodes(original,other):
        if tag in ('equal','replace'):
            result[a:b]=other[c:d]
    return result

def spans_for(line,tokens):
    """Use real gaps when available. Otherwise estimate boundaries by character width."""
    spans=line.spans
    if len(spans)==len(tokens):
        return spans
    start,end=spans[0][0],spans[-1][1]
    units=sum(map(len,tokens))+len(tokens)-1
    gaps=[(a[1]+b[0])//2 for a,b in zip(spans,spans[1:])]
    cuts=[start]
    used=0
    for word in tokens[:-1]:
        used+=len(word)+1
        ideal=start+round((used-.5)*(end-start)/units)
        gap=min(gaps,key=lambda x:abs(x-ideal),default=ideal)
        if abs(gap-ideal)>(end-start)/units*1.6 or gap<=cuts[-1] or gap>=end:
            gap=ideal
        cuts.append(max(cuts[-1],gap))
    return list(zip(cuts,cuts[1:]+[end]))

def enlarge(crop):
    k=min(4,max(1,180/crop.height))
    return ImageOps.expand(crop.resize(tuple(round(x*k) for x in crop.size),Image.Resampling.LANCZOS),12,'white')

def ambiguous(token):
    if re.search(r'[a-zA-Z]\d+[a-zA-Z]',token):
        return 'number inside a word'
    if re.search(r'[A-Za-z]',token) and re.search(r'[\u3400-\u9fff\ufffd{}<>]',token):
        return 'check mixed scripts or symbols'
    if re.fullmatch(r'[#~]+',token):
        return 'unclear symbol or strikeout'
    return None

def confidence(votes,flags,prob=None):
    if not votes:
        return 0.
    agree=Counter(votes).most_common(1)[0][1]/len(votes)
    score=.78 if len(votes)==1 else .53+.42*agree+min(.04,.02*(len(votes)-2))
    if prob is not None:
        score=.75*score+.25*prob
    if 'blur' in flags or 'estimated position' in flags:
        score-=.10
    if 'possible strikeout' in flags or 'unlocated' in flags or ambiguous(votes[0]):
        score=min(score,.55)
    return max(0.,score)

def compare(im,reader,mode='balanced',*,rotate=None,vocabulary=(),specialist=None,others=(),personal=None):
    page=Page(im,rotate)
    advanced=mode in ('accurate','maximum')
    maximum=mode=='maximum'
    # The model accepts a full page as context. Cropping always uses native pixels.
    context=Image.fromarray(page.rgb)
    context.thumbnail((1600,1600),Image.Resampling.LANCZOS)
    text=reader(context)
    notes=[f'Detected lines · {len(page.lines)}. Rotation {page.angle:g}°. Scores are provisional, uncalibrated.']
    if page.shadow:
        notes.append('Uneven lighting. Inspect faint strokes.')
    if page.ruled:
        notes.append('Long horizontal lines detected. Check rules, fractions and underlines.')
    lines=[x for x in text.splitlines() if x.strip()]
    variants=[]
    if advanced:
        for data in [page.clean,page.contrast]:
            alt=Image.fromarray(data).convert('RGB')
            alt.thumbnail((1600,1600))
            variants.append(reader(alt))
        if maximum:
            variants.extend(r(context) for r in others)
    if not lines and variants:
        text=next((x for x in variants if x.strip()),'')
        lines=[x for x in text.splitlines() if x.strip()]
    if mode!='fast' and page.lines and not lines:
        text='\n'.join(' '.join(reader(page.crop(i)).split()) for i in range(len(page.lines)))
        lines=[x for x in text.splitlines() if x.strip()]
    if not lines:
        return Result(text,[],notes+['No readable text. Inspect original.'])
    matched=len(lines)==len(page.lines)
    if not matched:
        notes.append(f'Page returned {len(lines)} lines. Check missing or duplicated lines. Locations are approximate.')
    alternatives=[[] for _ in lines]
    def collect(start,n,reading):
        rows=[s for s in reading.splitlines() if s.strip()]
        if len(rows)==n:
            for j,row in enumerate(rows):
                alternatives[start+j].append(row)
        elif reading.strip():
            notes.append(f'Check layout near line {start+1}. Alternate reading: {reading[:500]}')
    for alt in variants:
        collect(0,len(lines),alt)
    if not matched and page.lines and mode!='fast':
        for k in range(len(page.lines)):
            crop=reader(page.crop(k))
            if crop.strip():
                notes.append(f'Detected region {k+1} {page.box(page.lines[k].box)} · {crop.strip()[:500]}')
            else:
                notes.append(f'Unreadable region {k+1} {page.box(page.lines[k].box)}')
    if advanced and matched and len(lines)>=3:
        for a in range(0,len(lines)-2,3):
            b=min(len(lines),a+5)
            collect(a,b-a,reader(page.crop(a,b,view='contrast')))
    words=[]
    budget=8 if mode=='balanced' else 24
    offset=idx=0
    for raw in text.splitlines(keepends=True):
        if not raw.strip():
            offset+=len(raw)
            continue
        found=list(re.finditer(r'\S+',raw))
        tokens=[m.group() for m in found]
        line=page.lines[idx] if matched else None
        suspicious=not line or line.blurred or line.strikes or len(line.spans)!=len(tokens) or page.shadow or any(
            ambiguous(s) or re.search(r'[0-9#~?]|\ufffd|[a-z]y[a-z]',s) for s in tokens)
        if line and (advanced or mode=='balanced' and suspicious):
            retry=reader(page.crop(idx))
            if retry.strip():
                alternatives[idx].append(' '.join(retry.split()))
            if maximum:
                alternatives[idx].append(' '.join(reader(page.crop(idx,view='ink')).split()))
        evidence=[aligned(tokens,a.split()) for a in alternatives[idx]]
        spans=spans_for(line,tokens) if line else []
        for j,m in enumerate(found):
            token=m.group()
            flags=[ambiguous(token)] if ambiguous(token) else []
            votes=[token]+[a[j] for a in evidence if a[j]]
            if any(a[j] is None for a in evidence):
                flags.append('missing in another pass')
            box=(0,0,*im.size)
            prob=None
            if line:
                left,right=spans[j]
                pad=max(1,(line.box[3]-line.box[1])//14)
                left=max(0,left-pad)
                right=min(len(line.top),right+pad)
                box=page.box((left,line.box[1],right,line.box[3]))
                if len(spans)!=len(line.spans):
                    flags.append('estimated position')
                if line.blurred:
                    flags.append('blur')
                if any(left<line.spans[k][1] and right>line.spans[k][0] for k in line.strikes):
                    flags.append('possible strikeout')
            else:
                flags.append('unlocated')
            uncertain=len(set(votes))>1 or flags or re.search('[#~�]',token)
            candidates=[]
            if line and mode!='fast' and (uncertain or maximum or personal or advanced and specialist):
                crop=page.crop(idx,span=(left,right),view='rgb')
                if personal:
                    guess=personal(crop)
                    if guess and guess!=token:
                        flags.append("profile suggestion")
                        candidates.append(guess)
                if advanced and specialist:
                    guess,p,chars=specialist.read(crop)
                    if guess:
                        candidates.append(guess)
                        prob=p if guess==token else 1-p
                        for ci,choices in enumerate(chars):
                            if len(choices)>1 and choices[1][1]>.10:
                                candidates.append(guess[:ci]+choices[1][0]+guess[ci+1:])
                if (uncertain or maximum) and (budget>0 or maximum):
                    budget-=1
                    guess=reader(enlarge(crop)).strip()
                    if len(guess.split())==1 and len(guess)<=2*len(token)+3:
                        votes.append(guess)
                    if maximum or advanced and len(set(votes))>1:
                        for k,c in enumerate(token):
                            if not maximum and not any(aligned(token,v)[k]!=c for v in votes[1:]):
                                continue
                            a=left+int(k*(right-left)/len(token))
                            b=left+int((k+1)*(right-left)/len(token))
                            if b<=a:
                                continue
                            char=reader(enlarge(page.crop(idx,span=(a,b),view='rgb'))).strip()
                            if len(char)==1 and char!=c:
                                candidates.append(token[:k]+char+token[k+1:])
                            if not maximum:
                                break
            if len(set(votes))>1:
                flags.append('number ambiguity' if any(re.search(r'\d',s) for s in votes) else 'readings disagree')
            if len(votes)==1 and mode!='fast' and not flags:
                flags.append('single reading')
            score=confidence(votes,flags,prob)
            options=list(dict.fromkeys(x for x in votes+candidates if x and x!=token))
            options.sort(key=lambda x:(-votes.count(x),x not in vocabulary,-fuzz.ratio(token,x)))
            selected=token
            # Repeated visual support is required even for dictionary entries.
            if options and votes.count(options[0])>len(votes)/2 and votes.count(options[0])>=2:
                alt=options[0]
                if token.islower() and alt.islower() and token.isalpha() and alt.isalpha() and Levenshtein.distance(token,alt)<=1 and 'possible strikeout' not in flags:
                    selected=alt
                    options=[token]+options[1:]
            words.append(Reading(idx+1,offset+m.start(),offset+m.end(),selected,box,score,options,flags))
        idx+=1
        offset+=len(raw)
    revised=[]
    cursor=0
    pos=0
    for word in words:
        gap=text[cursor:word.start]
        revised.extend([gap,word.text])
        cursor=word.end
        word.start=pos+len(gap)
        word.end=pos=word.start+len(word.text)
    return Result(''.join(revised)+text[cursor:],words,notes)
