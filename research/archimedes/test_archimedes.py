import unittest, math
from archimedes import *
class TestCore(unittest.TestCase):
    def test_constants(self): self.assertAlmostEqual(ALPHA+BETA,1)
    def test_diagonal(self): self.assertAlmostEqual(lattice(2,2,2),4)
    def test_domain(self):
        for x in [0,-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError): lattice(x,1,1)
    def test_gate(self):
        for s in ['FAILED','AMBIGUOUS','UNTESTED']: self.assertEqual(rsi(2,5,s),2)
    def test_bound(self): self.assertTrue(2<=rsi(2,5,'VERIFIED')<=5)
    def test_eligibility(self): self.assertEqual(select([Candidate('blocked',9,9,9,False),Candidate('valid',1,1,1,True)]).name,'valid')
    def test_no_candidate(self): self.assertIsNone(select([]))
if __name__=='__main__': unittest.main(verbosity=2)
