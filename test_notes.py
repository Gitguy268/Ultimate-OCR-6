import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from page_eval import checked, english, evaluate

class PageTests(unittest.TestCase):
    def test_complete_lines(self):
        def word(text, line, left):
            return dict(text=text, type='H', line_idx=line, polygon={f'x{i}':left+i for i in range(4)})
        words = [word('end',2,5),word('day',1,60),word('one',1,3)]
        self.assertEqual(english(words),'one day\nend')
        self.assertEqual(english(words+[word('%NA%',3,0)]),'')
        with self.assertRaises(ValueError):
            checked(Path(__file__),'wrong')

    def test_spelling_challenge(self):
        from challenge import spelling_pages
        from ocr import guard_rewrite
        for _,_,raw,target in spelling_pages():
            self.assertEqual(raw.splitlines()[-1],target.splitlines()[-1])
            result,changes = guard_rewrite(raw,target)
            self.assertEqual(result,target)
            self.assertEqual(len(changes),3)

    def test_keep_edits_on_independent_lines(self):
        from ocr import guard_rewrite
        raw = 'Read teh book.  \n@teh 98\n'
        result,flags = guard_rewrite(raw,'Read the book.  \n@the 99\n')
        self.assertEqual(result,'Read the book.  \n@teh 98\n')
        self.assertEqual(len(flags),2)
        for proposal in ['the book now', 'the', 'the  book', 'the book\n', 'the book ']:
            self.assertEqual(guard_rewrite('teh book',proposal)[0],'teh book')

    def test_invalid_decoder_bytes(self):
        import subprocess
        import sys
        from ocr import llama
        run = subprocess.run
        def emit_invalid_bytes(cmd, **kwargs):
            return run([sys.executable,'-c','import sys; sys.stdout.buffer.write(bytes([97,154,98]))'],**kwargs)
        with patch('ocr.subprocess.run',side_effect=emit_invalid_bytes):
            self.assertEqual(llama(Image.new('RGB',(16,16)),'a','b','test',5),'a\ufffdb')

    def test_only_aggregate_results(self):
        samples = [('en','example', Image.new('RGB',(100,50)), 'teh server 98')]
        scores = evaluate(samples, lambda im:'teh server 98', lambda im:'the server 99')
        self.assertEqual(scores['groups']['en-guarded']['char_errors'],0)
        self.assertGreater(scores['groups']['en-auto']['char_errors'],0)
        self.assertNotIn('server',json.dumps(scores))

@unittest.skipUnless(find_spec('torch') and find_spec('transformers'),'Requires training packages')
class NoteTests(unittest.TestCase):
    def test_original_and_corrected_pixels_match(self):
        from train_notes import sample
        from corpus import FIXES
        for seed in range(1,10):
            im,q,raw = sample(seed,'train',False)
            other,p,corr = sample(seed,'train',True)
            self.assertEqual((im.tobytes(),q),(other.tobytes(),p))
            self.assertEqual(corr, '\n'.join(' '.join(FIXES.get(w,w) for w in line.split(' '))
                                             for line in raw.splitlines()))
            self.assertEqual('[doorgehaald]' in raw, bool(seed%2 and seed%3))

    def test_spelling_targets_preserve_ids(self):
        from train_notes import spelling
        from corpus import FIXES
        for n in range(97,109):
            _,_,target = spelling(n,'train')
            lines = target.splitlines()
            self.assertEqual(len(lines),4)
            protected = next(line for line in lines if line.endswith(' '+str(n)))
            self.assertTrue(any(typo in protected for typo in FIXES))
            for line in lines:
                if line != protected:
                    self.assertTrue(any(fix in line for fix in FIXES.values()))

    def test_wrong_base_refused(self):
        from merge import merge
        from model import adapt, torch
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'reader').mkdir()
            (root/'model.safetensors').write_bytes(b'unrelated base')
            path = root/'reader/adapter.safetensors'
            save_file({'tensor':torch.ones(1)},path,metadata=dict(model='reader',examples='1',base_sha256='wrong'))
            with patch('merge.shutil.disk_usage') as disk:
                disk.return_value.free = 20*1024**3
                with self.assertRaisesRegex(ValueError,'exact training base'):
                    merge(root,root/'out','reader',root)
            with self.assertRaisesRegex(ValueError,'pinned base'):
                adapt(None,path)
            self.assertFalse((root/'out').exists())
