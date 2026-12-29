import re
from datetime import date, datetime
NS=re.compile(r'^[a-z0-9-]+/[a-z0-9-]+@v[0-9]+$')
REQ=['namespace','issuer_id','subject_id','head','base','scope','sequence','status','evidence_refs','issued_at','expires_at']
STR=['namespace','issuer_id','subject_id','head','base','scope','status','issued_at','expires_at']
TRANS={'open':{'attested','revoked','superseded','unknown'},'attested':{'revoked','superseded','unknown'},'revoked':{'unknown'},'superseded':{'unknown'},'unknown':{'attested'}}
def _d(v):
 try:return datetime.fromisoformat(str(v).replace('Z','+00:00')).date()
 except Exception:
  try:return date.fromisoformat(str(v))
  except Exception:return None
def validate(r,head=None,base=None,prior=None,now=None,trusted_issuers=None,signature_verifier=None):
 if not isinstance(r,dict):return('unknown',['type:record'])
 reasons=['missing:'+k for k in REQ if k not in r]
 if reasons:return('unknown',reasons)
 for k in STR:
  if not isinstance(r[k],str) or not r[k].strip():reasons.append('type:'+k)
 if isinstance(r['namespace'],str) and not NS.match(r['namespace']):reasons.append('namespace')
 if not head:reasons.append('missing-expected-head')
 elif r['head']!=head:reasons.append('stale-head')
 if not base:reasons.append('missing-expected-base')
 elif r['base']!=base:reasons.append('stale-base')
 if r['status'] not in TRANS:reasons.append('status')
 if prior is not None:
  if prior not in TRANS or r['status'] not in TRANS.get(prior,set()):reasons.append('transition')
 elif r['status'] in {'revoked','superseded'}:reasons.append('prior-required')
 if isinstance(r['sequence'],bool) or not isinstance(r['sequence'],int) or r['sequence']<0:reasons.append('sequence')
 issued,expires,current=_d(r['issued_at']),_d(r['expires_at']),_d(now) if now else None
 if not issued:reasons.append('issued_at')
 if not expires:reasons.append('expires_at')
 if not current:reasons.append('missing-now')
 elif expires and expires<=current:reasons.append('expired')
 elif issued and issued>current:reasons.append('issued-in-future')
 ev=r['evidence_refs']
 if not isinstance(ev,list):reasons.append('type:evidence_refs')
 elif not ev:
  if not isinstance(r.get('no_evidence_reason'),str) or not r['no_evidence_reason'].strip():reasons.append('empty-evidence')
 else:
  seen={}
  for item in ev:
   if not isinstance(item,dict) or any(not isinstance(item.get(k),str) or not item[k].strip() for k in ('source','head','date','provenance')):reasons.append('evidence-item');continue
   key=(item['source'],item['head']);payload=(item['date'],item['provenance'])
   if key in seen and seen[key]==payload:reasons.append('duplicate-evidence')
   elif key in seen:reasons.append('conflicting-evidence')
   seen[key]=payload
 if trusted_issuers is None:reasons.append('authority-unknown')
 elif r['issuer_id'] not in trusted_issuers:reasons.append('untrusted-issuer')
 if signature_verifier is None:reasons.append('crypto-unknown')
 elif not signature_verifier(r):reasons.append('signature')
 return('pass' if not reasons else 'unknown',sorted(set(reasons)))
def resolve_status(records):
 if not records:return('unknown',['empty'])
 issuers={r.get('issuer_id') for r in records if isinstance(r,dict)}
 if len(issuers)!=1:return('unknown',['conflicting-issuers'])
 top=max(r['sequence'] for r in records);winners=[r for r in records if r['sequence']==top]
 if len({r['status'] for r in winners})!=1:return('unknown',['sequence-tie'])
 return(winners[0]['status'],[])
def validate_receipt(r):
 req=['directive','status','result','evidence','deviation','open_items','next_action','date','rejected','deferred']
 if not isinstance(r,dict):return('unknown',['type:receipt'])
 reasons=['missing:'+k for k in req if k not in r]
 if reasons:return('unknown',reasons)
 for k in ('directive','status','result','deviation','next_action'):
  if not isinstance(r[k],str) or not r[k].strip():reasons.append('type:'+k)
 for k in ('evidence','open_items','rejected','deferred'):
  if not isinstance(r[k],list):reasons.append('type:'+k)
 if not _d(r['date']):reasons.append('date')
 return('pass' if not reasons else 'unknown',sorted(set(reasons)))
