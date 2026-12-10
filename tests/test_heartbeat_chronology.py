import hashlib
import json
import time
import unittest
from garvis.heartbeat_chronology import HeartbeatRecorder, STAGES
from garvis.article_xix_learning import freeze_math
from garvis.article_xix_math import Measurement, ALPHA, BETA


def witness(previous=.7):
    return freeze_math(previous, {k:Measurement(v,k,'fraction','synthetic fixture','2026-12-10T00:00:00+00:00') for k,v in [('observer',.8),('actor',.6),('bridge',.9)]})


def execute(rec, *, match=True, status='VERIFIED', math=None):
    if math is None: math=witness()
    rec.run_stage('RAW_PRE',lambda:{'source':'fixture input','observation':2})
    rec.run_stage('PREDICT',lambda:{'source':'fixture rule','prediction':4,'math_witness':math})
    rec.run_stage('ACT',lambda:{'source':'local transform','result':2*2})
    rec.run_stage('RAW_POST',lambda:{'source':'fixture oracle','observation':4 if match else 5})
    rec.run_stage('DIFF',lambda:{'source':'comparison','matches':match})
    rec.run_stage('VERIFY',lambda:{'source':'fixture verifier','status':status})
    return rec.learn()


class ChronologyTests(unittest.TestCase):
    def test_order_and_latency(self):
        r=HeartbeatRecorder(.7); execute(r); p=r.report()
        self.assertEqual(tuple(x.stage for x in r.records),STAGES)
        self.assertEqual(p['status'],'COMPLETE')
        self.assertEqual(p['total_latency_ns'],p['stage_latency_sum_ns']+p['interstage_overhead_ns'])
        self.assertGreaterEqual(p['interstage_overhead_ns'],0)
        for x in r.records:
            self.assertEqual(x.latency_ns,x.end_ns-x.start_ns)
            self.assertGreaterEqual(x.latency_ns,0)
            self.assertEqual(hashlib.sha256(x.payload_json.encode()).hexdigest(),x.payload_sha256)
            self.assertTrue(x.started_at.endswith('+00:00'))
        for a,b in zip(r.records,r.records[1:]): self.assertLessEqual(a.end_ns,b.start_ns)
    def test_verified_transition(self):
        r=execute(HeartbeatRecorder(.7))['rsi']; self.assertTrue(r['updated'])
        self.assertAlmostEqual(r['next_state'],.7**BETA*witness()['coherence']**ALPHA)
    def test_failed_hold(self):
        r=execute(HeartbeatRecorder(.7),match=False,status='FAILED'); self.assertEqual(r['heartbeat_verification'],'FAILED'); self.assertEqual(r['rsi']['next_state'],.7); self.assertFalse(r['rsi']['updated'])
    def test_ambiguous_hold(self):
        r=execute(HeartbeatRecorder(.7),match=None,status='AMBIGUOUS'); self.assertFalse(r['rsi']['updated']); self.assertEqual(r['rsi']['next_state'],.7)
    def test_no_initial_state(self):
        r=execute(HeartbeatRecorder(None),math=freeze_math(None,None)); self.assertIsNone(r['rsi']['next_state']); self.assertFalse(r['rsi']['updated'])
    def test_frozen_snapshot(self):
        r=HeartbeatRecorder(.7); d={'source':'input','observation':[2]}; r.run_stage('RAW_PRE',lambda:d); d['observation'][0]=9; x=r.snapshot('RAW_PRE'); x['observation'][0]=8; self.assertEqual(r.snapshot('RAW_PRE')['observation'],[2])
    def test_prediction_frozen_before_action(self):
        r=HeartbeatRecorder(.7); r.run_stage('RAW_PRE',lambda:{'source':'input','observation':2}); p={'source':'rule','prediction':[4],'math_witness':witness()}; r.run_stage('PREDICT',lambda:p); p['prediction'][0]=9; r.run_stage('ACT',lambda:{'source':'local','result':r.snapshot('PREDICT')['prediction'][0]}); self.assertEqual(r.snapshot('PREDICT')['prediction'],[4]); self.assertEqual(r.snapshot('ACT')['result'],4)
    def test_skipped_stage(self):
        r=HeartbeatRecorder(.7); called=[]
        with self.assertRaises(ValueError): r.run_stage('ACT',lambda:called.append(1))
        self.assertFalse(called); self.assertEqual(r.report()['status'],'INCOMPLETE')
    def test_duplicate_stage(self):
        r=HeartbeatRecorder(.7); r.run_stage('RAW_PRE',lambda:{'source':'input','observation':2})
        with self.assertRaises(ValueError): r.run_stage('RAW_PRE',lambda:{})
        self.assertEqual(len(r.records),1)
    def test_false_comparison_cannot_verify(self):
        r=HeartbeatRecorder(.7)
        with self.assertRaises(ValueError): execute(r,match=False)
        self.assertEqual(r.report()['status'],'ERROR'); self.assertEqual(r.records[-1].stage,'VERIFY'); self.assertEqual(r.records[-1].outcome,'ERROR')
        with self.assertRaises(ValueError): r.learn()
    def test_invalid_verification(self):
        r=HeartbeatRecorder(.7)
        with self.assertRaises(ValueError): execute(r,status=True)
        self.assertEqual(r.report()['status'],'ERROR')
    def test_custom_learning_blocked(self):
        r=HeartbeatRecorder(.7); called=[]
        with self.assertRaises(ValueError): r.run_stage('LEARN',lambda:called.append(1))
        self.assertFalse(called)
    def test_closed(self):
        r=HeartbeatRecorder(.7); execute(r)
        with self.assertRaises(ValueError): r.learn()
    def test_missing_source(self):
        r=HeartbeatRecorder(.7)
        with self.assertRaises(ValueError): r.run_stage('RAW_PRE',lambda:{'observation':2})
        self.assertEqual(r.records[0].outcome,'ERROR')
    def test_operation_failure_preserved(self):
        r=HeartbeatRecorder(.7)
        def fail(): raise RuntimeError('synthetic')
        with self.assertRaises(RuntimeError): r.run_stage('RAW_PRE',fail)
        self.assertEqual(json.loads(r.records[0].payload_json),{'error_type':'RuntimeError'})
        with self.assertRaises(ValueError): r.run_stage('RAW_PRE',lambda:{})
    def test_timing_includes_callback_and_gap(self):
        r=HeartbeatRecorder(.7)
        def delayed(): time.sleep(.002); return {'source':'fixture','observation':2}
        r.run_stage('RAW_PRE',delayed); time.sleep(.002)
        r.run_stage('PREDICT',lambda:{'source':'rule','prediction':4,'math_witness':witness()})
        self.assertGreaterEqual(r.records[0].latency_ns,2_000_000)
        self.assertGreaterEqual(r.report()['interstage_overhead_ns'],2_000_000)
    def test_reentrant_stage_blocked(self):
        r=HeartbeatRecorder(.7)
        with self.assertRaises(ValueError): r.run_stage('RAW_PRE',lambda:r.run_stage('RAW_PRE',lambda:{}))
        self.assertEqual(len(r.records),1); self.assertEqual(r.report()['status'],'ERROR')
    def test_nonfinite_payload(self):
        r=HeartbeatRecorder(.7)
        with self.assertRaises(ValueError): r.run_stage('RAW_PRE',lambda:{'source':'fixture','observation':float('nan')})
        self.assertEqual(r.report()['status'],'ERROR')
    def test_tampered_math_witness(self):
        w=witness(); w['coherence']=1.0; r=execute(HeartbeatRecorder(.7),math=w); self.assertFalse(r['rsi']['updated'])
    def test_empty_report(self):
        r=HeartbeatRecorder(None).report(); self.assertIsNone(r['total_latency_ns']); self.assertEqual(r['status'],'INCOMPLETE')
