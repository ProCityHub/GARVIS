from validator import validate
BASE={'namespace':'job-a/interface@v1','issuer_id':'job-a','subject_id':'interface','head':'h','base':'b','scope':'docs','sequence':1,'status':'attested','evidence_refs':[{'source':'pr272'}]}
def test_valid(): assert validate(BASE,'h','b')[0]=='pass'
def test_invalid(): assert validate({**BASE,'namespace':'JobA/interface@v1'})[0]=='unknown'
def test_stale(): assert 'stale-head' in validate(BASE,'x','b')[1]
def test_empty(): assert 'empty-evidence' in validate({**BASE,'evidence_refs':[]})[1]
