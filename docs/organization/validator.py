import re
NS=re.compile(r'^[a-z0-9-]+/[a-z0-9-]+@v[0-9]+$')
REQ=['namespace','issuer_id','subject_id','head','base','scope','sequence','status','evidence_refs']
def validate(r,head=None,base=None):
 reasons=[]
 for k in REQ:
  if k not in r: reasons.append('missing:'+k)
 if reasons: return ('unknown',reasons)
 if not NS.match(str(r['namespace'])): reasons.append('namespace')
 if head and r['head']!=head: reasons.append('stale-head')
 if base and r['base']!=base: reasons.append('stale-base')
 if r['status'] not in {'open','attested','revoked','superseded','unknown'}: reasons.append('status')
 if not isinstance(r['sequence'],int): reasons.append('sequence')
 if not isinstance(r['evidence_refs'],list): reasons.append('evidence_refs')
 elif not r['evidence_refs'] and not r.get('no_evidence_reason'): reasons.append('empty-evidence')
 return ('pass' if not reasons else 'unknown',reasons)
