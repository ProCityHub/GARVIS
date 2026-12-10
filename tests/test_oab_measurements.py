import math
import unittest
from dataclasses import replace
from garvis.oab_measurements import CountEvidence, measure_oab, PROTOCOL
from garvis.article_xix_math import ALPHA, BETA, lattice_c

class OABTests(unittest.TestCase):
    def setUp(self):
        self.rows = {role: CountEvidence(role, n, 10, 'synthetic fixture:'+role,
                     '2026-12-10T00:00:00+00:00', 'synthetic-scope', PROTOCOL)
                     for role,n in [('observer',8),('actor',6),('bridge',9)]}
    def result(self, **changes):
        return measure_oab(**(self.rows | changes))
    def test_canonical(self):
        r=self.result()
        self.assertAlmostEqual(r.coherence, .8*.6**ALPHA*.9**BETA)
        self.assertEqual(r.coherence,lattice_c(.8,.6,.9))
        self.assertEqual(r.status,'HYPOTHESIS_UNDER_TEST')
    def test_missing(self):
        r=self.result(bridge=None)
        self.assertIsNone(r.coherence)
        self.assertEqual(len(r.evidence),2)
    def test_zero(self):
        r=self.result(actor=replace(self.rows['actor'],numerator=0))
        self.assertIsNone(r.coherence)
        self.assertEqual(r.evidence[1].numerator,0)
    def test_empty(self):
        self.assertIsNone(self.result(actor=replace(self.rows['actor'],numerator=0,denominator=0)).coherence)
    def test_swapped(self):
        with self.assertRaises(ValueError): self.result(actor=self.rows['bridge'])
    def test_scope(self):
        with self.assertRaises(ValueError): self.result(actor=replace(self.rows['actor'],scope='other'))
    def test_legacy_scalar(self):
        with self.assertRaises(ValueError): self.result(bridge=1.0)
    def test_bad_counts(self):
        for n,d in [(11,10),(-1,10),(True,10),(1,False),(1.5,10),(1,-1)]:
            with self.subTest(n=n,d=d), self.assertRaises(ValueError):
                replace(self.rows['actor'],numerator=n,denominator=d)
    def test_provenance(self):
        with self.assertRaises(ValueError): replace(self.rows['actor'],source=' ')
    def test_timestamp(self):
        with self.assertRaises(ValueError): replace(self.rows['actor'],observed_at='2026-12-10T00:00:00')
    def test_protocol(self):
        with self.assertRaises(ValueError): replace(self.rows['actor'],protocol='other')
    def test_measurements_preserved(self):
        r=self.result()
        self.assertEqual(tuple(self.rows.values()),r.evidence)
        self.assertEqual(dict(r.measurements)['bridge'].source,self.rows['bridge'].source)
        self.assertEqual(dict(r.measurements)['actor'].value,.6)
    def test_no_default(self):
        with self.assertRaises(TypeError): measure_oab(observer=self.rows['observer'],actor=self.rows['actor'])
    def test_perfect(self):
        r=measure_oab(**{k:replace(v,numerator=10) for k,v in self.rows.items()})
        self.assertEqual(r.coherence,1.0)
    def test_article_xix_handoff(self):
        from garvis.article_xix_learning import freeze_math, replay_math
        r=self.result()
        frozen=freeze_math(.7,dict(r.measurements))
        self.assertEqual(frozen['coherence'],r.coherence)
        held=replay_math(.7,frozen,False)
        self.assertEqual(held['next_state'],.7)
        self.assertFalse(held['updated'])
        verified=replay_math(.7,frozen,True)
        self.assertAlmostEqual(verified['next_state'],.7**BETA*r.coherence**ALPHA)
    def test_article_xix_missing_handoff(self):
        from garvis.article_xix_learning import freeze_math, replay_math
        r=self.result(bridge=None)
        self.assertIsNone(r.coherence)
        frozen=freeze_math(.7,None)
        self.assertEqual(replay_math(.7,frozen,True)['next_state'],.7)
