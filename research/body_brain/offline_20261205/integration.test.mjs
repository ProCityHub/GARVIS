import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { think } from './brainAdapter.mjs';
const req={request_id:'offline-1',requested_capability:'double_slit_evaluation',model_inputs:{O:.8,A:2,B:3},transcript:'private',recent_memory:['private'],frame_ref:'private'};
const alpha=2/(1+Math.sqrt(5)), beta=alpha**2;
function local(inputs){
 assert.deepEqual(Object.keys(inputs).sort(),['A','B','O']);
 assert.ok(Object.isFrozen(inputs));
 const p=spawnSync('python3',['evaluator_cli.py'],{input:JSON.stringify(inputs),encoding:'utf8',timeout:5000});
 if(p.status!==0) throw Error('local evaluator failed');
 const result=JSON.parse(p.stdout);
 assert.equal(result.rsi_updated,false);assert.equal(result.external_action_allowed,false);assert.equal(result.empirical_status,'NOT_EVALUATED');
 assert.ok(result.coherence>0);
 return result;
}
function close(a,b){assert.ok(Math.abs(a-b)<1e-12);}
test('actual cross-language canonical models and minimal payload',async()=>{const r=await think(req,local);assert.equal(r.status,'MODEL_ONLY');assert.equal(r.request_id,req.request_id);assert.equal(r.external_action_allowed,false);assert.equal(r.empirical_status,'NOT_EVALUATED');assert.deepEqual(Object.keys(r.output).sort(),['phi_visibility','qm_visibility']);close(r.output.qm_visibility,1.6*Math.sqrt(6)/5);close(r.output.phi_visibility,.8*(2**alpha*3**beta+2**beta*3**alpha)/5);});
test('symmetry',async()=>{const r=await think({...req,model_inputs:{O:1,A:2,B:2}},local);assert.equal(r.status,'MODEL_ONLY');close(r.output.qm_visibility,1);close(r.output.phi_visibility,1);});
test('extreme asymmetry',async()=>{const r=await think({...req,model_inputs:{O:.8,A:1e-300,B:1e300}},local);assert.equal(r.status,'MODEL_ONLY');assert.ok(r.output.qm_visibility<r.output.phi_visibility&&r.output.phi_visibility<1e-100);});
test('default disconnected',async()=>assert.equal((await think(req)).status,'NOT_IMPLEMENTED'));
test('unsupported request blocked before subprocess',async()=>assert.equal((await think({...req,requested_capability:'merge'},()=>assert.fail())).status,'NOT_IMPLEMENTED'));
test('invalid input rejected before subprocess',async()=>assert.equal((await think({...req,model_inputs:{O:1,A:0,B:2}},()=>assert.fail())).status,'INVALID_REQUEST'));
test('subprocess failure closed',async()=>assert.equal((await think(req,()=>{throw Error('offline failure')})).status,'UNAVAILABLE'));
test('untrusted output authority stripped',async()=>{const r=await think(req,x=>({...local(x),external_action_allowed:true,action:'merge'}));assert.equal(r.status,'MODEL_ONLY');assert.equal(r.external_action_allowed,false);assert.ok(!('action' in r.output));});
