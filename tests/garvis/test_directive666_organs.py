"""Synthetic Directive 666 organ contract regressions."""
import unittest
from garvis.directive666_organs import ORGANS, STAGES, next_stage

class OrganTests(unittest.TestCase):
    def test_count(self): self.assertEqual(len(ORGANS), 11)
    def test_roles(self):
        for organ in ORGANS.values():
            self.assertTrue(set(organ.roles) <= {'O','A','B'})
            self.assertTrue(organ.input and organ.output and organ.failure)
    def test_immutable(self):
        with self.assertRaises(TypeError): ORGANS['new'] = None
    def test_prefixes(self):
        for i, stage in enumerate(STAGES): self.assertEqual(next_stage(STAGES[:i]), stage)
        self.assertIsNone(next_stage(STAGES))
    def test_bad_order(self):
        for history in [('ACT',), ('RAW_PRE','ACT'), STAGES+('LEARN',)]:
            with self.assertRaises(ValueError): next_stage(history)

if __name__ == '__main__': unittest.main()
