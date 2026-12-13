import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from PIL import Image
import ocr
from documents import read

def row(text):
    return [ocr.Word(s,95,i*60,50,12) for i,s in enumerate(text.split())]

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_reading_order(self):
        blocks={(1,1,1):[ocr.Word('address',90,1,20,10,40)],
                (2,1,1):[ocr.Word('heading',90,240,20,10,5)],
                (2,1,2):[ocr.Word('date',90,240,20,10,60)]}
        self.assertEqual([r[0].text for r in ocr.reading_order(blocks)],['heading','date','address'])

    def test_guard_rewrite(self):
        a='Ik heb gisteren 17 dozen gekregen.'
        self.assertEqual(ocr.guard_rewrite(a,'I received 17 boxes yesterday.')[0],a)
        self.assertEqual(ocr.guard_rewrite(a,a.replace('17','12'))[0],a)
        self.assertEqual(ocr.guard_rewrite(a.replace('gisteren','gistren'),a)[0],a)

    def test_numeric(self):
        for text,wrong in [('Total € 10,20','Total € 10,29'), ('Order AB9321','Order AB932I'),
                           ('Contact a@abc.com','Contact b@abc.com')]:
            self.assertEqual(ocr.combine([row(text)],wrong,True)[0],text)

    def test_code_vote(self):
        im=Image.new('RGB',(480,120),'white')
        words=[ocr.Word('AOBC341Z',71,20,190,20,30)]
        ocr.verify_codes(im,[words],'A0BC34IZ',lambda _: 'A0BC341Z')
        self.assertEqual(words[0].text,'A0BC341Z')
        ocr.verify_codes(im,[words],'A0BC34IZ',lambda _: 'A0BC349Z')
        self.assertEqual(words[0].text,'A0BC341Z')

    def test_spaces(self):
        self.assertEqual(ocr.combine([row('Prijsperstuk')],'Prijs per stuk')[0],'Prijs per stuk')

    def test_repeat(self):
        self.assertEqual(ocr.combine([row('11'),row('11')],'11')[0],'11\n11')

    def test_handwriting(self):
        self.assertEqual(ocr.combine([],'abc\nxyz')[0],'abc\nxyz')

    def test_outputs(self):
        p=self.root/'words.txt'
        p.write_text('ëÿ ∀\n€ 0,00')
        out=self.root/'out'
        with patch('sys.argv',['ocr',str(p),'--out',str(out)]):
            ocr.main()
        self.assertEqual(sorted(x.name for x in out.iterdir()),['description.md','text.txt'])
        self.assertEqual((out/'text.txt').read_text(),p.read_text()+'\n')

    def test_images(self):
        a,b=[Image.new('RGB',(90,100),c) for c in ['white','blue']]
        for ext in ['.tiff','.gif','.pdf']:
            f=self.root/('two'+ext)
            a.save(f,save_all=True,append_images=[b])
            self.assertEqual(len(list(read(f))),2)
        for ext in ['.jpg','.bmp','.png','.webp']:
            f=self.root/('one'+ext)
            b.save(f)
            self.assertEqual(next(read(f)).image.size,b.size)

    def test_office(self):
        pic=io.BytesIO()
        Image.new('RGB',(128,96),'red').save(pic,'PNG')
        for ext,xml in [('docx','word/document.xml'),('pptx','ppt/slides/slide1.xml'),('odt','content.xml')]:
            p=self.root/('sample.'+ext)
            with zipfile.ZipFile(p,'w') as z:
                z.writestr(xml,'<doc><p><t>Hello 25</t></p></doc>')
                z.writestr('Pictures/figure.png',pic.getvalue())
            parts=list(read(p))
            self.assertEqual(parts[0].text,'Hello 25')
            self.assertEqual(parts[1].image.size,(128,96))
        p=self.root/'sheet.xlsx'
        with zipfile.ZipFile(p,'w') as z:
            z.writestr('xl/sharedStrings.xml','<sst><si><t>abc</t></si></sst>')
            z.writestr('xl/worksheets/sheet1.xml','<sheet><row><c r="A1" t="s"><v>0</v></c><c r="C1"><v>08</v></c></row></sheet>')
        self.assertEqual(next(read(p)).text,'abc\t\t08')

if __name__=='__main__':
    unittest.main()
