import unittest
from garvis.article_xix_math import Measurement, ALPHA, BETA
from garvis.article_xix_learning import freeze_math, replay_math

class RSIBoundary(unittest.TestCase):
    def setUp(self):
        self.previous = .7
        self.witness = freeze_math(self.previous, {role: Measurement(value, role, 'fraction', 'synthetic fixture', '2026-12-10T00:00:00+00:00') for role,value in [('observer',.8),('actor',.6),('bridge',.9)]})
    def test_explicit_true(self):
        r = replay_math(self.previous,self.witness,True)
        self.assertTrue(r['updated'])
        self.assertAlmostEqual(r['next_state'],self.previous**BETA*self.witness['coherence']**ALPHA)
    def test_false(self):
        r = replay_math(self.previous,self.witness,False)
        self.assertFalse(r['updated'])
        self.assertEqual(r['next_state'],self.previous)
    def test_truthy_strings(self):
        for status in ('FAILED','AMBIGUOUS','VERIFIED'):
            with self.subTest(status=status):
                r=replay_math(self.previous,self.witness,status)
                self.assertFalse(r['updated'])
                self.assertEqual(r['next_state'],self.previous)
    def test_truthy_integer(self):
        r=replay_math(self.previous,self.witness,1)
        self.assertFalse(r['updated'])
        self.assertEqual(r['next_state'],self.previous)
    def test_missing_measurements(self):
        r=replay_math(self.previous,freeze_math(self.previous,None),True)
        self.assertEqual(r['next_state'],self.previous)
        self.assertFalse(r['updated'])
    def test_changed_witness(self):
        r=replay_math(self.previous,{**self.witness,'coherence':1.0},True)
        self.assertFalse(r['updated'])
    def test_stale_previous(self):
        r=replay_math(.6,self.witness,True)
        self.assertEqual(r['next_state'],.6)
        self.assertFalse(r['updated'])
    def test_no_seed(self):
        r=replay_math(None,freeze_math(None,None),True)
        self.assertIsNone(r['next_state'])
        self.assertFalse(r['updated'])
    def test_recursive_updates(self):
        previous=self.previous
        for _ in range(20):
            w={**self.witness,'previous':previous}
            r=replay_math(previous,w,True)
            self.assertAlmostEqual(r['next_state'],previous**BETA*w['coherence']**ALPHA)
            previous=r['next_state']
        self.assertAlmostEqual(previous,self.witness['coherence'],places=7)
