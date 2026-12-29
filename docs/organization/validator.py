import re
from datetime import date,datetime,timezone
NS=re.compile(r'^[a-z0-9-]+/[a-z0-9-]+@v[0-9]+$')
REQ=['namespace','issuer_id','subject_id','head','base','scope','sequence','status','evidence_refs','issued_at','expires_at']
STR=['namespace','issuer_id','subject_id','head','base','scope','status','issued_at','expires_at']
TRANS={'open':{'attested','revoked','superseded','unknown'},'attested':{'revoked','superseded','unknown'},'revoked':{'unknown'},'superseded':{'unknown'},'unknown':{'attested'}}
def _dt(v):
 if not isinstance(v,str):return None
 try:
  x=datetime.fromisoformat(v.replace('Z','+00:00'))
  return x if x.tzinfo else x.replace(tzinfo=timezone.utc)
 except Exception:
  try:
   d=date.fromisoformat(v);return datetime(d.year,d.month,d.day,tzinfo=timezone.utc)
  except Exception:return None
def _d(v):
 x=_dt(v);return x.date() if x else None
def validate(r,head=None,base=None,prior=None,prior_sequence=None,now=None,trusted_issuers=None,signature_verifier=None):
 if not isinstance(r,dict):return('unknown',['type:record'])
 reasons=['missing:'+k for k in REQ if k not in r]
 if reasons:return('unknown',reasons)
 for k in STR:
  if not isinstance(r[k],str) or not r[k].strip():reasons.append('type:'+k)
 if isinstance(r['namespace'],str) and not NS.match(r['namespace']):reasons.append('namespace')
 if not isinstance(head,str) or not head:reasons.append('missing-expected-head')
 elif r['head']!=head:reasons.append('stale-head')
 if not isinstance(base,str) or not base:reasons.append('missing-expected-base')
 elif r['base']!=base:reasons.append('stale-base')
 status=r['status'] if isinstance(r['status'],str) else None
 if status not in TRANS:reasons.append('status')
 if prior is not None:
  if not isinstance(prior,str) or prior not in TRANS or status not in TRANS.get(prior,set()):reasons.append('transition')
 reasons.append('prior-required') if prior is None and status!='open' else None;reasons.append('genesis-sequence') if status=='open' and r['sequence']!=0 else None
 seq_ok=isinstance(r['sequence'],int) and not isinstance(r['sequence'],bool) and r['sequence']>=0
 reasons.append('sequence') if not seq_ok else None;reasons.append('missing-prior-sequence') if prior_sequence is None and not(status=='open' and r['sequence']==0) else None
 if prior_sequence is not None and (not isinstance(prior_sequence,int) or isinstance(prior_sequence,bool) or not seq_ok or r['sequence']<=prior_sequence):reasons.append('sequence-monotonic')
 issued,expires,current=_dt(r['issued_at']),_dt(r['expires_at']),_dt(now)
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
   if not isinstance(item,dict) or any(not isinstance(item.get(k),str) or not item[k].strip() for k in ('source','head','date','provenance')) or not _d(item.get('date')):reasons.append('evidence-item');continue
   key=(item['source'],item['head'],item['date'],item['provenance']);short=key[:2]
   if key in seen:reasons.append('duplicate-evidence')
   elif short in seen:reasons.append('conflicting-evidence')
   seen[key]=1;seen[short]=1
 if trusted_issuers is None:reasons.append('authority-unknown')
 else:
  try:
   if r['issuer_id'] not in trusted_issuers:reasons.append('untrusted-issuer')
  except Exception:reasons.append('authority-unknown')
 if signature_verifier is None:reasons.append('crypto-unknown')
 else:
  try:
   if signature_verifier(r) is not True:reasons.append('signature')
  except Exception:reasons.append('verifier-error')
 return('pass' if not reasons else 'unknown',sorted(set(reasons)))
def resolve_status(records):
 if not isinstance(records,list) or not records:return('unknown',['empty'])
 for r in records:
  if not isinstance(r,dict) or not isinstance(r.get('issuer_id'),str) or not r['issuer_id'] or not isinstance(r.get('status'),str) or r['status'] not in TRANS or not isinstance(r.get('sequence'),int) or isinstance(r.get('sequence'),bool) or r['sequence']<0:return('unknown',['malformed-record'])
 if len({r['issuer_id'] for r in records})!=1:return('unknown',['conflicting-issuers'])
 top=max(r['sequence'] for r in records);winners=[r for r in records if r['sequence']==top]
 if len({r['status'] for r in winners})!=1:return('unknown',['sequence-tie'])
 return(winners[0]['status'],[])
def validate_receipt(r):
 req=['directive','status','result','evidence','deviation','open_items','next_action','date','rejected','deferred','expected','observed']
 if not isinstance(r,dict):return('unknown',['type:receipt'])
 reasons=['missing:'+k for k in req if k not in r]
 if reasons:return('unknown',reasons)
 for k in ('directive','status','result','deviation','next_action'):
  if not isinstance(r[k],str) or not r[k].strip():reasons.append('type:'+k)
 if not isinstance(r.get('status'),str) or r['status'] not in {'open','complete','unknown','blocked'}:reasons.append('status')
 for k in ('evidence','open_items','rejected','deferred'):
  if not isinstance(r[k],list) or any(not isinstance(x,(str,dict)) for x in r[k]):reasons.append('type:'+k)
 if isinstance(r.get('evidence'),list):
  for x in r['evidence']:
   if isinstance(x,dict) and any(not isinstance(x.get(k),str) or not x[k].strip() for k in ('source','head','date','provenance')):reasons.append('evidence-item')
 reasons.append('date') if not _d(r['date']) else None;reasons.append('expected-observed') if any(not isinstance(r[k],dict) or any(not isinstance(r[k].get(x),str) or not r[k][x].strip() for x in ('head','base','status')) for k in ('expected','observed')) else None
 return('pass' if not reasons else 'unknown',sorted(set(reasons)))
