"""Synthetic local tests; no hardware or quantum verification."""
import unittest
from math_brain import ALPHA,BETA,coherence,candidates,run
class TestMathBrain(unittest.TestCase):
    def fixture(self,**changes):
        args=dict(raw_pre=2,prediction=3,action_delta=1,raw_post=3,
                  tolerance=0,o=1,a=4,b=9,r_before=2)
        args.update(changes)
        return run(**args)
    def test_alpha_beta(self): self.assertAlmostEqual(ALPHA+BETA,1)
    def test_scale(self): self.assertAlmostEqual(coherence(8,12,20),16*coherence(2,3,5))
    def test_mirror(self): self.assertAlmostEqual(coherence(2,3,5)*coherence(2,5,3),60)
    def test_order_and_learning(self):
        h=self.fixture()
        self.assertEqual([r[0] for r in h.records],
          ["RAW_PRE","PREDICT","ACT","RAW_POST","DIFF","VERIFY","LEARN"])
        self.assertTrue(h.verified)
        self.assertAlmostEqual(h.r_after,2**BETA*coherence(1,4,9)**ALPHA)
    def test_failed(self):
        h=self.fixture(raw_post=4)
        self.assertFalse(h.verified)
        self.assertEqual(h.r_before,h.r_after)
        self.assertEqual(h.records[1][1],3)
    def test_untrusted(self):
        h=self.fixture(trusted=False)
        self.assertFalse(h.verified)
        self.assertEqual(h.r_before,h.r_after)
    def test_dimensions(self):
        for d in range(2,8): self.assertEqual(len(candidates(((1,2,3),)*d)),d)
    def test_invalid(self):
        with self.assertRaises(ValueError): coherence(0,1,1)
        with self.assertRaises(ValueError): self.fixture(tolerance=-1)
if __name__=="__main__": unittest.main()
