import unittest
from dataclasses import FrozenInstanceError
from garvis.directive666_cognition import brain, will, judgment

class CognitiveTests(unittest.TestCase):
    def test_prediction(self):
        self.assertAlmostEqual(brain(2, 2, 2, 1).coherence, 4)
    def test_frozen(self):
        p = brain(2, 2, 2)
        with self.assertRaises(FrozenInstanceError):
            p.coherence = 5
    def test_will(self):
        self.assertEqual(will(brain(2, 2, 2)), {'goal': 'COMPARE_CANDIDATE', 'execution_authorized': False})
    def test_invalid(self):
        for v in (0, -1, float('nan'), float('inf'), True):
            p = brain(v, 2, 2)
            self.assertIsNone(p.coherence)
            self.assertEqual(will(p)['goal'], 'REQUEST_VALID_INPUT')
    def test_hold(self):
        for previous in (None, 1, 4):
            self.assertEqual(judgment(brain(2, 2, 2, previous)), {'status': 'AMBIGUOUS', 'next_state': previous, 'empirical_verified': False})
    def test_bad_previous(self):
        with self.assertRaises(ValueError):
            brain(2, 2, 2, 0)
