"""Fresh synthetic regression cases with new templates and font families."""
from PIL import Image, ImageDraw

from corpus import FONTS, font, glyph

MARKER = '../MarkerFelt.ttc'
SCRIPT = 'SnellRoundhand.ttc'
PRINT = 'Baskerville.ttc'
# Each pair contains the visible text followed by its conservative correction, if any.
CASES = [
    ('nl', MARKER, 'De trein rijdt langs het weiland.'),
    ('nl', SCRIPT, 'In juni schijnt de zon hier lang.'),
    ('nl', MARKER, 'Ik blijf vandag thuis.', 'Ik blijf vandaag thuis.'),
    ('en', SCRIPT, 'The garden gate is locked.'),
    ('en', MARKER, 'Please bring teh blue folder.', 'Please bring the blue folder.'),
    ('en', SCRIPT, 'Meet me at the bridge at noon.'),
    ('mixed', MARKER, 'Sla de backup op in New Folder.'),
    ('mixed', SCRIPT, 'Ask Willem where de markt is.'),
    ('mixed', MARKER, '@teh en CloudBee gaan live om 19:45.'),
    ('numbers', MARKER, '684 + 316 = 1000'),
    ('numbers', SCRIPT, '17-05-2027 08:15'),
    ('numbers', MARKER, 'Order QO10B9 / 48,75 EUR'),
    ('printed', PRINT, 'Order 1669\nSubtotal 42.00\nTax 8.82\nTotal 50.82'),
    ('printed', PRINT, 'Afspraak op 16 mei\nBalie 3, kamer B14\nNeem uw pas mee.'),
    ('paragraph', MARKER, 'Will you join the call?\nMijn microfoon doet het weer.\nWe start at 14:30.'),
    ('page', SCRIPT, 'Reis naar Zeeland\nVerzamel bij het station.\nDe bus gaat om 09:20.\nPak een warme trui.\nNeem wat brood mee.\nTot zaterdag!'),
]

def cases():
    for category, style, text, *correction in CASES:
        face = font(FONTS / style, 52 if style == SCRIPT else 38)
        if not all(glyph(face, c) for c in set(text) if not c.isspace()):
            raise ValueError(f'Missing glyph in {style} for {text}')
        draw = ImageDraw.Draw(Image.new('RGB', (1, 1)))
        x, y, r, b = draw.multiline_textbbox((0, 0), text, font=face, spacing=18)
        im = Image.new('RGB', (r-x+64, b-y+48), '#fffcf6')
        ImageDraw.Draw(im).multiline_text((32-x, 24-y), text, fill='#162648', font=face, spacing=18)
        yield category, im, text, correction[0] if correction else text

def digits():
    """UCI Optical Recognition of Handwritten Digits, CC BY 4.0, evaluation only."""
    from sklearn.datasets import load_digits
    from random import Random
    data = load_digits()
    indices = Random(311).sample(range(len(data.target)), 100)
    for start in range(0, 100, 50):
        im = Image.new('RGB', (564, 404), 'white')
        rows = []
        for j in range(5):
            offset = start + j*10
            row = indices[offset:offset+10]
            rows.append(''.join(str(data.target[i]) for i in row))
            for col, idx in enumerate(row):
                pixels = (255 - data.images[idx]*255/16).astype('uint8')
                tile = Image.fromarray(pixels).resize((52, 64), Image.Resampling.BICUBIC)
                im.paste(tile, (22+52*col, 16+j*76))
        text = '\n'.join(rows)
        yield 'digits', im, text, text


def mixed_pages():
    for i in range(8):
        text = (f'Vraag {4*i} in the main chat.\nEdit file TX-{30+i} voor vrijdag.\n'
                f'@teh leest de update om {10+i}:30.\nSave de map op disk {i}.')
        im = Image.new('RGB',(800,320),'white')
        face = font(FONTS/(MARKER if i%2 else SCRIPT),42)
        ImageDraw.Draw(im).multiline_text((20,16),text,font=face,fill='#192254',spacing=16)
        yield 'mixed',im,text,text


def spelling_pages():
    from corpus import FIXES
    lines = [
        'De winkel sluit vandag vroeg.', 'Ik zag hem gistren nog.', 'De midag is vrij.',
        'Dat kan natuulijk ook.', 'Wat gebeurdt er nu?', 'Ik hebb geen haast.',
        'Alle kinderenen zijn welkom.', 'We leave tomorow at noon.', 'I will recieve a reply.',
        'Open teh window slowly.', 'Check the postal adress.', 'Mind your spellling here.',
    ]
    for i in range(0,len(lines),3):
        group = lines[i:i+3]+['@teh  ID-vandag  adress@example.org']
        im = Image.new('RGB',(800,248),'white')
        ImageDraw.Draw(im).multiline_text((20,16),'\n'.join(group),font=font(FONTS/MARKER,38),
                                         fill='#162648',spacing=14)
        target = [' '.join(FIXES.get(word,word) for word in line[:-1].split(' '))+line[-1]
                  for line in group[:3]]+[group[-1]]
        yield 'spelling',im,'\n'.join(group),'\n'.join(target)
