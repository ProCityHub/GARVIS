from validator import validate,resolve_status,validate_receipt
E={'source':'pr272','head':'h','date':'2026-12-28','provenance':'job-a'}
BASE={'namespace':'job-a/interface@v1','issuer_id':'job-a','subject_id':'interface','head':'h','base':'b','scope':'docs','sequence':1,'status':'attested','evidence_refs':[E],'issued_at':'2026-12-28','expires_at':'2027-01-28'}
KW=dict(head='h',base='b',prior='open',prior_sequence=0,now='2026-12-28',trusted_issuers={'job-a'},signature_verifier=lambda r:True)
def test_valid():assert validate(BASE,**KW)==('pass',[])
def test_authority_crypto_unknown():
 r=validate(BASE,head='h',base='b',prior='open',prior_sequence=0,now='2026-12-28')
 assert r[0]=='unknown' and 'authority-unknown' in r[1] and 'crypto-unknown' in r[1]
def test_invalid_namespace_type():
 assert 'namespace' in validate({**BASE,'namespace':'JobA/interface@v1'},**KW)[1]
 assert 'type:namespace' in validate({**BASE,'namespace':1},**KW)[1]
def test_stale_and_missing_expected():
 assert 'stale-head' in validate(BASE,**{**KW,'head':'x'})[1]
 assert 'stale-base' in validate(BASE,**{**KW,'base':'x'})[1]
 assert 'missing-expected-head' in validate(BASE,base='b')[1]
def test_sequence_bool_negative():
 assert 'sequence' in validate({**BASE,'sequence':True},**KW)[1]
 assert 'sequence' in validate({**BASE,'sequence':-1},**KW)[1]
def test_expiry_transition():
 assert 'expired' in validate({**BASE,'expires_at':'2026-12-28'},**KW)[1]
 assert 'transition' in validate(BASE,**{**KW,'prior':'revoked'})[1]
def test_empty_duplicate_conflict():
 assert 'empty-evidence' in validate({**BASE,'evidence_refs':[]},**KW)[1]
 assert 'duplicate-evidence' in validate({**BASE,'evidence_refs':[E,E]},**KW)[1]
 assert 'conflicting-evidence' in validate({**BASE,'evidence_refs':[E,{**E,'provenance':'other'}]},**KW)[1]
def test_resolve_tie_conflict():
 assert resolve_status([{'issuer_id':'a','sequence':2,'status':'revoked'},{'issuer_id':'a','sequence':2,'status':'attested'}])[0]=='unknown'
 assert resolve_status([{'issuer_id':'a','sequence':2,'status':'revoked'},{'issuer_id':'b','sequence':3,'status':'attested'}])[0]=='unknown'
def test_receipt():
 r={'directive':'d','status':'open','result':'r','evidence':[],'deviation':'none','open_items':[],'next_action':'n','date':'2026-12-28','rejected':[],'deferred':[],'expected':{'head':'h','base':'b','status':'open'},'observed':{'head':'h','base':'b','status':'open'}}
 assert validate_receipt(r)==('pass',[])
 assert validate_receipt({k:v for k,v in r.items() if k!='date'})[0]=='unknown'
def test_malformed_monotonic_verifier():
 assert resolve_status([{'issuer_id':'a','sequence':'2','status':[]}])[0]=='unknown'
 assert validate({**BASE,'status':[]},**KW)[0]=='unknown'
 assert 'sequence-monotonic' in validate(BASE,**{**KW,'prior_sequence':1})[1]
def test_genesis_and_receipt_bypass():
 assert 'genesis-sequence' in validate({**BASE,'status':'open','sequence':1},**{**KW,'prior':None})[1]
 r={'directive':'d','status':'open','result':'r','evidence':[],'deviation':'none','open_items':[],'next_action':'n','date':'2026-12-28','rejected':[],'deferred':[],'expected':{},'observed':{}}
 assert 'expected-observed' in validate_receipt(r)[1]
 def boom(r):raise ValueError('x')
 assert 'verifier-error' in validate(BASE,**{**KW,'signature_verifier':boom})[1]
def test_missing_prior_sequence():assert 'missing-prior-sequence' in validate(BASE,**{k:v for k,v in KW.items() if k!='prior_sequence'})[1]

