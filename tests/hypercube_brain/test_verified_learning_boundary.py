"""Regression tests for the verified predictive-memory boundary."""
import unittest
from hypercube_brain.core import HypercubeBrainEngine

class VerifiedLearningTests(unittest.TestCase):
    def setUp(self):
        self.brain = HypercubeBrainEngine()

    def learn(self, outcome, verified):
        return self.brain.learn_action_effect(action='move', observed_outcome=outcome, verified=verified)

    def test_unverified_cold_start(self):
        result = self.learn('wrong', False)
        self.assertEqual(self.brain.predict('move'), (None, 0.0))
        self.assertFalse(self.brain.effects)
        self.assertFalse(self.brain.plasticity)
        self.assertIsNone(result['plasticity_weight'])
        self.assertEqual(self.brain.events[-1]['observed'], 'wrong')

    def test_verified_learning(self):
        self.learn('right', True)
        self.assertEqual(self.brain.predict('move'), ('right', 1.0))
        self.assertAlmostEqual(self.brain.plasticity['move->right'], .58)

    def test_repeated_unverified_outcomes(self):
        self.learn('right', True)
        for _ in range(100):
            self.learn('wrong', False)
        self.assertEqual(self.brain.predict('move'), ('right', 1.0))
        self.assertEqual(dict(self.brain.effects['move']), {'right': 1})
        self.assertEqual(len(self.brain.events), 101)

    def test_unverified_known_outcome_holds_weight(self):
        self.learn('right', True)
        before = dict(self.brain.plasticity)
        self.learn('right', False)
        self.assertEqual(self.brain.plasticity, before)
        self.assertEqual(self.brain.effects['move']['right'], 1)

    def test_truthy_nonboolean_not_verified(self):
        for status in ('AMBIGUOUS', 'FAILED', 1, None):
            self.learn('wrong', status)
        self.assertFalse(self.brain.effects)
        self.assertFalse(self.brain.plasticity)
        self.assertTrue(all(e['verified'] is False for e in self.brain.events))

    def test_verified_contradiction_can_learn(self):
        self.learn('right', True)
        record = self.learn('different', True)
        self.assertTrue(record['prediction_error'])
        self.assertEqual(dict(self.brain.effects['move']), {'right':1, 'different':1})
        self.assertEqual(self.brain.predict('move')[1], .5)

if __name__ == '__main__':
    unittest.main()
