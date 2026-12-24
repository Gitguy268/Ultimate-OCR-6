import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image,ImageDraw,ImageFont

from benchmark import measure,summarize
from sources import approved
from handwriting import aligned,compare,confidence
from layout import Page
from ocr import guard_rewrite
from personal import Profile
from studio import replace_word

def image():
    im=Image.new('RGB',(1800,680),'white')
    d=ImageDraw.Draw(im)
    for i in range(3):
        d.text((70,40+i*200),'test 600',font=ImageFont.load_default(size=120),fill='#192a4a')
    return im

class HandwritingTests(unittest.TestCase):
    def test_native_crops(self):
        im=image()
        raw=im.tobytes()
        p=Page(im,0)
        self.assertEqual(len(p.lines),3)
        self.assertEqual(im.tobytes(),raw)
        self.assertLess(p.scale,1)
        for i,line in enumerate(p.lines):
            x,y,r,b=p.box(line.box)
            self.assertTrue(0<=x<r<=im.width and 0<=y<b<=im.height)
            self.assertAlmostEqual(r-x,p.crop(i).width,delta=2)
            self.assertLess(p.crop(i).height,200)
        self.assertEqual(len(Page(im.rotate(90,expand=True)).lines),3)

    def test_fast_preserves_layout(self):
        text='test  600\n\ntest\t600\ntest 600'
        seen=[]
        def read(im):
            seen.append(im.size)
            return text
        result=compare(image(),read,'fast',rotate=0)
        self.assertEqual(len(seen),1)
        self.assertEqual(result.text,text)
        self.assertEqual([w.text for w in result.words],text.split())
        replace_word(result,0,'longer')
        replace_word(result,3,'777')
        self.assertEqual(result.text,'longer  600\n\ntest\t777\ntest 600')

    def test_ambiguity(self):
        readings=iter(['test 600\ntest 600\ntest 600','test Geo','Geo'])
        result=compare(image(),lambda im:next(readings,'test Geo'),'accurate',rotate=0)
        self.assertIn('600',result.text)
        self.assertIn('Geo',result.words[1].alternatives)
        self.assertIn('number ambiguity',result.words[1].flags)
        self.assertEqual(aligned(['a','b','c'],['a','c']),['a',None,'c'])
        self.assertLess(confidence(['ab','ab'],['possible strikeout']),.7)
        for word in ('een1huis','klein><adeau','de曲ente','~'):
            self.assertLess(confidence([word,word,word],[]),.70)

    def test_rewrites(self):
        cases=[('Vandaag even loggen op de server','Vandaag even loggen on the server'),
               ('We spelen met Thijs','We spelen met Tijs'),('ch8 6,9/10','ch9 6,9/10'),
               ('@vandag','@vandaag'),('https://x.nl/vandag','https://x.nl/vandaag'),
               ('vandag@example.org','vandaag@example.org'),('','invention'),
               ('goed  zo','goed zo'),('FireFox','firefox'),('x²','x³')]
        for raw,bad in cases:
            self.assertEqual(guard_rewrite(raw,bad)[0],raw)
        self.assertEqual(guard_rewrite('ik ga vandag!','ik ga vandaag!')[0],'ik ga vandaag!')

    def test_unmatched(self):
        result=compare(image(),lambda im:'test','balanced',rotate=0)
        self.assertIn('unlocated',result.words[0].flags)
        self.assertLess(result.words[0].score,.7)
        self.assertEqual(compare(Image.new('RGB',(80,50),'white'),lambda im:'').words,[])

    def test_metrics(self):
        m=summarize(measure('600\nabc\nxyz','Geo\nxyz'))
        self.assertEqual(m['missing'],1)
        self.assertEqual(m['numeric_accuracy'],0)
        self.assertAlmostEqual(m['wer'],2/3)

    def test_profiles(self):
        with self.assertRaises(ValueError):
            Profile('../leak')
        with patch('personal.DRIVE',Path('/not-a-mounted-drive')),self.assertRaises(OSError):
            Profile('writer')
        with tempfile.TemporaryDirectory() as tmp,patch('personal.DRIVE',Path(tmp)),patch.object(Profile,'check'):
            profile=Profile('synthetic')
            im=image()
            profile.remember('page',(1,2,3,4),im,'tost','test')
            self.assertEqual(profile.suggest(im),'test')
            self.assertEqual(profile.summary()[2][('o','e')],1)
            with self.assertRaises(ValueError):
                profile.fit()
            (profile.root/'previous.safetensors').write_bytes(b'old')
            profile.rollback()
            self.assertEqual((profile.root/'adapter.safetensors').read_bytes(),b'old')
            profile.db.close()

    def test_sources(self):
        row=dict(source='CATMuS Modern',license='CC-BY-4.0',verified=True,training_rights_verified=True,
                 writer='writer',page='a',attribution='citation',text='hi',image='a.png',sha256='hash',
                 origin='collection',language='eng',writing_type='handwritten',transforms=[],split='test')
        self.assertTrue(approved(row))
        self.assertTrue(approved(dict(row,source='LvW-Handwriting',license='CC-BY-4.0')))
        for key,bad in [('source','IAM'),('license','unverified'),('training_rights_verified',False),
                        ('verified',False),('writing_type','printed'),('language','deu'),('teacher','Hello!')]:
            self.assertFalse(approved(dict(row,**{key:bad})))

    def test_generated_separation(self):
        if not Path('data/pilot').exists():
            self.skipTest('Generate pilot first')
        sets=[list(map(json.loads,Path(f'data/pilot/{s}.jsonl').read_text().splitlines())) for s in ('train','val','test')]
        for key in ('sha256','text','writer','page'):
            seen=set()
            for rows in sets:
                values={r[key] for r in rows}
                self.assertFalse(seen.intersection(values))
                seen.update(values)
        self.assertEqual(len(sets[0]),2000)

if __name__=='__main__':
    unittest.main()
