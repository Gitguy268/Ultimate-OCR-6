from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image

from autocorrect_eval import score
from challenge import CASES
from corpus import FIXES, STYLES, PRINT
from ocr import guard_rewrite, Reader
from public_dataset import export
from webia_gguf import separate

class ReleaseTests(unittest.TestCase):
    def test_guard_protected_and_mixed_text(self):
        for typo,fix in FIXES.items():
            for pattern in ('@{}','#{}','a+{}@example.org','https://a.org/?q={}',
                            'ID-{}','{}.nl','{}3','{}-123','{}@x.org'):
                raw='Vandaag play '+pattern.format(typo)
                self.assertEqual(guard_rewrite(raw,raw.replace(typo,fix))[0],raw)
            raw=f'We spelen met Thijs. Please check ({typo})!'
            self.assertEqual(guard_rewrite(raw,raw.replace(typo,fix))[0],raw.replace(typo,fix))
        for proposed in ('We gaan online','Ik speel on the server','Wij spelen op server 5',
                         'Wij spelen op server 6'+'a'*180):
            literal='Wij spelen op server 6'
            self.assertEqual(guard_rewrite(literal,proposed)[0],literal)
        self.assertEqual(guard_rewrite('teh midag','the midag')[0],'the midag')

    def test_quant_choice(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'reader-Q5_K_M.gguf').touch()
            self.assertEqual(Reader(folder=root).quant,'Q5_K_M')
            (root/'reader-Q8_0.gguf').touch()
            self.assertEqual(Reader(folder=root).quant,'Q8_0')
            self.assertEqual(Reader(folder=root,quant='Q5_K_M').quant,'Q5_K_M')

    def test_new_templates(self):
        fonts=set(PRINT.values()).union(*STYLES.values())
        self.assertTrue(all(face not in fonts for _,face,*_ in CASES))
        for _,_,text,*target in CASES:
            if target:
                self.assertEqual(guard_rewrite(text,target[0])[0],target[0])

    def test_alignment_checks_pixels(self):
        reading={'rows':[dict(sha256='wrong',reference='hello',prediction='hello')]}
        with self.assertRaises(ValueError):
            score(reading,reading,[('en',Image.new('RGB',(16,16)),'hello','hello')])

    def test_webia_rows(self):
        for name,n,k in [('attn_qkv_gate',8192,6144),('ssm_beta_alpha',32,16)]:
            data=np.arange(n*4,dtype=np.uint8).reshape(n,4)
            items=separate(f'blk.2.{name}.weight',data)
            self.assertEqual(len(items[0][1]),k)
            np.testing.assert_array_equal(np.concatenate([v for _,v in items]),data)
            with self.assertRaises(ValueError):
                separate(f'blk.2.{name}.weight',data[:-1])
        self.assertEqual(items[0][0],'blk.2.ssm_beta.weight')
        self.assertEqual(items[1][0],'blk.2.ssm_alpha.weight')

    @unittest.skipUnless(Path('data/pilot').exists(),'Requires local pilot')
    def test_font_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'STIXTwoMath.otf').write_bytes(b'unknown')
            with self.assertRaises(ValueError):
                export(root,root/'out')
            self.assertFalse((root/'out').exists())
