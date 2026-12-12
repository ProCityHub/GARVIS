"""GARVIS overlay smoke tests using generated synthetic fixtures only."""
import json
import unittest
from garvis.prosyncai_review.adapter import check_context, load_json, review_evidence, CANONICAL_REVISION, CANONICAL_BLOBS
from garvis.prosyncai_review.bridge import BASE
from garvis.prosyncai_review.core import digest, STAGES

def context():
    return {'repository':'ProCityHub/GARVIS','base_sha':BASE,'governance_sha':CANONICAL_REVISION,
            'governance_blobs':dict(CANONICAL_BLOBS),'scope':'SYNTHETIC_REVIEW_ONLY'}

def fixture():
    event={'source':'SYNTHETIC_FIXTURE','signals':[]}; rows=[]; prev='0'*64
    for i,stage in enumerate(STAGES,1):
        payloads={'RAW_PRE':event,'PREDICT':{'classification':'NO_ALERT','rule':'any recognized synthetic signal => REVIEW','status':'HYPOTHESIS_UNDER_TEST'},
                  'ACT':{'action':'LOCAL_NO_ACTION','prediction_sha256':prev,'external_effect':False},
                  'RAW_POST':{'classification':'NO_ALERT','source':'SYNTHETIC_ORACLE','not_real_world_evidence':True},
                  'DIFF':{'predicted':'NO_ALERT','observed':'NO_ALERT','match':True},'VERIFY':{'verdict':'PASS','scope':'synthetic classification only'},
                  'LEARN':{'OAB_source':'absent','OAB_inputs':None,'coherence_candidate':None,'RSI_before':None,'RSI_after':None,'RSI_candidate':None,'status':'NO_RESONANT_ESTIMATE','verdict':'PASS'}}
        body={'seq':i,'previous_sha256':prev,'episode':'a'*32,'stage':stage,'utc':'2026-12-11T00:00:00Z','latency_ns':1,'elapsed_ns':i,'payload':payloads[stage]}
        prev=digest(body); rows.append({'body':body,'sha256':prev})
    return json.dumps(rows).encode(),prev

class OverlaySmokeTests(unittest.TestCase):
    def test_review_only(self):
        raw,head=fixture(); r=review_evidence(raw,head,context()); self.assertEqual(r['evidence']['verdicts']['PASS'],1)
        for field in ('memory_write','external_actions','protected_action_authorized','operational_rsi_update','identity_authenticated','runtime_integration_verified'):
            self.assertIs(r[field],False)
    def test_wrong_anchor(self):
        raw,_=fixture(); self.assertRaises(ValueError,review_evidence,raw,'b'*64,context())
    def test_wrong_revision(self):
        c=context(); c['base_sha']='b'*40; self.assertRaises(ValueError,check_context,c)
    def test_duplicate_json(self): self.assertRaises(ValueError,load_json,b'{"a":1,"a":2}')
    def test_nonfinite_json(self): self.assertRaises(ValueError,load_json,b'[1e999]')
    def test_scope_drift(self):
        c=context(); c['scope']='EXECUTE'; self.assertRaises(ValueError,check_context,c)
