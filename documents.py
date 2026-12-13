"""Decode document parts, rendering scanned pages and retaining native text."""
from dataclasses import dataclass
import io
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

@dataclass
class Part:
    title: str
    text: str = ''
    image: Image.Image | None = None
    note: str = ''

def run(*cmd):
    args = list(map(str,cmd))
    result = subprocess.run(args,capture_output=True,timeout=240)
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed: {result.stderr.decode(errors="replace")[-500:]}')
    return result.stdout

def rgb(im):
    im = ImageOps.exif_transpose(im)
    if 'A' in im.getbands() or 'transparency' in im.info:
        layer=im.convert('RGBA')
        white=Image.new('RGB',layer.size,'white')
        white.paste(layer,mask=layer.getchannel('A'))
        return white
    return im.convert('RGB')

def frames(source,title):
    try:
        with Image.open(source) as im:
            for i,frame in enumerate(ImageSequence.Iterator(im),1):
                yield Part(f'{title} · frame {i}' if getattr(im,'n_frames',1)>1 else title,image=rgb(frame))
    except UnidentifiedImageError:
        if isinstance(source,Path) and shutil.which('sips') and source.suffix.lower() in {'.heif','.heic','.jp2','.dng','.avif'}:
            with tempfile.TemporaryDirectory() as d:
                f=Path(d)/'frame.png'
                run('sips','-s','format','png',source,'--out',f)
                yield Part(title,image=rgb(Image.open(f)),note='Converted through sips. Only the primary image is available.')
        else:
            raise

def pdf(path):
    with tempfile.TemporaryDirectory() as d:
        pages = run('pdftotext','-layout','-enc','UTF-8',path,'-').decode().split('\f')
        if pages and not pages[-1].strip():
            pages.pop()
        if not pages:
            raise ValueError('PDF contains no pages')
        for i,txt in enumerate(pages,1):
            span=['-f',i,'-l',i]
            run('pdftoppm',*span,'-singlefile','-scale-to',2600,'-png',path,Path(d)/'p')
            page=rgb(Image.open(Path(d)/'p.png'))
            images=run('pdfimages','-list',*span,path).decode().splitlines()
            count=sum(bool(re.match(r'\s*\d+\s+\d+\s+image\s',row)) for row in images)
            yield Part(f'Page {i}',txt.rstrip(),page,f'PDF page with {count} embedded raster image(s).')
            if count and txt.strip():
                prefix=Path(d)/f'fig{i}-'
                run('pdfimages',*span,'-png',path,prefix)
                for j,f in enumerate(sorted(Path(d).glob(prefix.name+'*.png')),1):
                    with Image.open(f) as im:
                        if min(im.size)<24 or im.mode=='1':
                            continue
                        yield Part(f'Page {i}, embedded graphic {j}',image=rgb(im),
                                   note='May duplicate page text, or be a mask or background.')

def natural(s):
    return [int(x) if x.isdigit() else x for x in re.split('(\\d+)',s)]

def tag(node):
    return node.tag.split('}')[-1]

def paragraphs(root):
    for p in root.iter():
        if tag(p) not in ('p','h'):
            continue
        if 'opendocument' in p.tag:
            yield ''.join(p.itertext())
        else:
            yield ''.join((n.text or '') if tag(n)=='t' else '\t' if tag(n)=='tab' else '\n' if tag(n)=='br' else '' for n in p.iter())

def sheet(root, shared):
    for row in root.findall('.//{*}row'):
        line=[]
        for c in row.findall('{*}c'):
            col=0
            for ch in re.findall('[A-Z]',c.get('r','')):
                col=col*26+ord(ch)-64
            line.extend(['']*max(0,min(col,16384)-1-len(line)))
            v=c.findtext('{*}v','')
            if c.get('t')=='s' and v:
                v=shared[int(v)]
            elif c.get('t')=='inlineStr':
                v=''.join(c.itertext())
            elif not v and c.find('{*}f') is not None:
                v='='+c.findtext('{*}f')
            line.append(v)
        yield '\t'.join(line)

def office(path):
    with zipfile.ZipFile(path) as z:
        if sum(x.file_size for x in z.infolist()) > 512*1024**2:
            raise ValueError('Expanded document exceeds 512 MiB')
        names=sorted(z.namelist(),key=natural)
        shared=[]
        if 'xl/sharedStrings.xml' in names:
            shared=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        parts=[s for s in names if re.fullmatch(r'word/(document|header\d+|footer\d+|footnotes|endnotes)\.xml|ppt/slides/slide\d+\.xml|xl/worksheets/sheet\d+\.xml|content\.xml',s)]
        if not parts:
            raise ValueError('Unsupported Office archive')
        for n in parts:
            root=ET.fromstring(z.read(n))
            rows=sheet(root,shared) if n.startswith('xl/') else paragraphs(root)
            yield Part(n,'\n'.join(rows),note='Native text in XML order. Embedded pictures follow as separate items.')
        for n in names:
            if re.match(r'^(word/media|ppt/media|xl/media|Pictures)/.+',n):
                try:
                    yield from frames(io.BytesIO(z.read(n)),n)
                except (UnidentifiedImageError,OSError):
                    yield Part(n,note='Embedded object could not be decoded.')

def read(path):
    path=Path(path).expanduser().resolve(strict=True)
    ext=path.suffix.lower()
    if ext=='.pdf':
        yield from pdf(path)
    elif ext in {'.docx','.pptx','.xlsx','.odt','.ods','.odp','.docm','.xlsm','.pptm'}:
        yield from office(path)
    elif ext in {'.txt','.csv','.tsv','.md','.json','.xml','.log'}:
        yield Part(path.name,path.read_text(encoding='utf-8-sig'),note='Native UTF-8 text.')
    elif ext in {'.doc','.rtf','.html','.htm'} and shutil.which('textutil'):
        yield Part(path.name,run('textutil','-convert','txt','-stdout','-noload',path).decode(),note='Text conversion only. Images are unavailable.')
    elif ext in {'.doc','.rtf','.ppt','.xls','.html','.htm','.epub'} and shutil.which('soffice'):
        with tempfile.TemporaryDirectory() as d:
            run('soffice',f'-env:UserInstallation={(Path(d)/"profile").as_uri()}','--headless','--convert-to','pdf','--outdir',d,path)
            yield from pdf(Path(d)/(path.stem+'.pdf'))
    else:
        yield from frames(path,path.name)
