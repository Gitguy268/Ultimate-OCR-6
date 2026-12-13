"""Small checks that run when the optional training packages are installed."""
from importlib.util import find_spec
import unittest

@unittest.skipUnless(find_spec('torch') and find_spec('safetensors'),'Training dependencies not installed')
class TrainingTests(unittest.TestCase):
    def test_ctc(self):
        from specialist import ALPHABET,decode,torch
        ids=[ALPHABET.index(c)+1 if c else 0 for c in ('6','6','0',None,'0','0')]
        logits=torch.full((len(ids),len(ALPHABET)+1),-10.)
        logits[range(len(ids)),ids]=10
        text,confidence,choices=decode(logits)
        self.assertEqual(text,'600')
        self.assertGreater(confidence,.99)
        self.assertEqual(len(choices),3)

    @unittest.skipUnless(find_spec('transformers'),'Missing transformers')
    def test_delta(self):
        from model import Delta,torch
        layer=torch.nn.Linear(8,4,bias=False)
        x=torch.randn(1,8)
        for rank in [8,16]:
            delta=Delta(layer,rank)
            torch.testing.assert_close(layer(x),delta(x))
            torch.nn.init.normal_(delta.b.weight)
            merged=layer.weight+2*delta.b.weight@delta.a.weight
            torch.testing.assert_close(x@merged.T,delta(x))

if __name__=='__main__':
    unittest.main()
