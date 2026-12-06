"""Synthetic research controls; framework architect Adrien D. Thomas / ProCityHub."""
import numpy as np, json, hashlib, time, datetime
from pathlib import Path
from directive666_math import coherence,next_rsi,ALPHA,BETA
from prime_oab_reciprocal import lattice_antipode_ordinal,prime_mirror_defects
clock=time.perf_counter_ns
start=clock(); stages={}; last=start
def stage(s):
 global last
 now=clock(); stages[s]=now-last; last=now
raw={'source':'local synthetic controls','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seed':666,'qubits':[2,4,6,8,10],'tolerance':1e-10}
Path('raw_pre.json').write_text(json.dumps(raw,indent=2)); stage('RAW_PRE')
pred={'real_translation_error':0,'mirror_roundtrip_error':0,'phase_probabilities':[1,0],'sector_mixing_probability':1,'bell_local_difference':0,'bell_joint_difference':1,'rsi_error':0,'prime_antipodes':True,'bell_pair_schmidt_ranks':[2,4,8,16,32],'rank_one_discarded_weights':[.5,.75,.875,.9375,.96875]}
b=json.dumps(pred,sort_keys=True).encode(); Path('prediction.json').write_bytes(b); digest=hashlib.sha256(b).hexdigest(); stage('PREDICT')
rng=np.random.default_rng(666); H=np.array([[1,1],[1,-1]])/np.sqrt(2); X=np.array([[0,1],[1,0]]); Z=np.diag([1,-1]); a=np.array([1,1])/np.sqrt(2); b=np.array([1,-1])/np.sqrt(2)
errors=[]; mirrors=[]
for _ in range(32):
 v=rng.normal(size=8)+1j*rng.normal(size=8); v/=np.linalg.norm(v); u,_=np.linalg.qr(rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))); r=np.block([[u.real,-u.imag],[u.imag,u.real]])@np.r_[v.real,v.imag]; w=u@v; errors.append(float(np.max(np.abs(w-(r[:8]+1j*r[8:]))))); p=(v[:4]+v[::-1][:4])/np.sqrt(2); q=(v[:4]-v[::-1][:4])/np.sqrt(2); recovered=np.r_[(p+q)/np.sqrt(2),((p-q)/np.sqrt(2))[::-1]]; mirrors.append(float(np.max(np.abs(v-recovered))))
bellp=np.eye(2)/np.sqrt(2); bellm=Z@bellp; joint=np.kron(X,X); vp=bellp.ravel(); vm=bellm.ravel(); ranks=[]; discarded=[]; scaling=[]
for n in raw['qubits']:
 k=2**(n//2); t=clock(); s=np.linalg.svd(np.eye(k)/np.sqrt(k),compute_uv=False); scaling.append({'qubits':n,'rank':int(np.count_nonzero(s>1e-10)),'dense_complex128_bytes':16*2**n,'svd_ns':clock()-t}); ranks.append(scaling[-1]['rank']); discarded.append(float(sum(s[1:]**2)))
r=1.; c=7.5
for _ in range(8): r=next_rsi(r,c,verification='VERIFIED')
obs={'real_translation_error':max(errors),'mirror_roundtrip_error':max(mirrors),'phase_probabilities':[float(abs((H@v)[0])**2) for v in (a,b)],'sector_mixing_probability':float(abs(np.vdot(b,Z@a))**2),'bell_local_difference':float(max(np.max(abs(bellp@bellp.T-bellm@bellm.T)),np.max(abs(bellp.T@bellp-bellm.T@bellm)))),'bell_joint_difference':float(abs(np.vdot(vp,joint@vp)-np.vdot(vm,joint@vm))/2),'rsi_error':abs(r-7.5**(1-BETA**8)),'prime_antipodes':all(lattice_antipode_ordinal(lattice_antipode_ordinal(i))==i for i in range(96)),'bell_pair_schmidt_ranks':ranks,'rank_one_discarded_weights':discarded}
stage('ACT'); Path('raw_post.json').write_text(json.dumps({'observations':obs,'scaling':scaling,'rsi':r},indent=2)); stage('RAW_POST')
assert hashlib.sha256(Path('prediction.json').read_bytes()).hexdigest()==digest
checks={k:bool(np.allclose(obs[k],v,atol=1e-10,rtol=0)) for k,v in pred.items()}; stage('DIFF'); verified=all(checks.values()); stage('VERIFY'); learning={'synthetic_controls_pass':verified,'P_equals_BQP':'OPEN','live_RSI_update':False}; stage('LEARN')
result={'checks':checks,'prediction_sha256':digest,'latency_ns':stages,'total_ns':clock()-start,'learning':learning}; Path('result.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); print(json.dumps(obs,indent=2)); assert verified
