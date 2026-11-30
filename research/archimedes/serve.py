"""ARCHIMEDES PLE adapter prototype — Adrien D. Thomas / ProCityHub."""
import asyncio, json, os, base64, uuid, time
import httpx
from websockets.asyncio.server import serve
from archimedes import lattice
SYSTEM='Use OAB and Hypercube Heartbeat: RAW_PRE, PREDICT, ACT, RAW_POST, DIFF, VERIFY, LEARN. Inspect inputs, freeze predictions before actions, verify units and calculations, write required deliverables early. Never fabricate values or evidence. Use only authorized task tools. Lattice C=O*A^alpha*B^beta only with defined positive measured inputs. Do not claim consciousness. No task data retained between sessions. Report actual deliverables and limitations.'
def spec(name, fields, required):
    return dict(type='function',function=dict(name=name,description={'exec':'Execute shell command in task container','read_file':'Read task file','write_file':'Write UTF-8 task file','http':'Call declared MCP endpoint','lattice':'Calculate canonical Lattice Law from measured inputs'}[name],parameters=dict(type='object',properties={k:dict(type=v) for k,v in fields.items()},required=required)))
TOOLS=[spec('exec',{'command':'string','timeout_sec':'integer'},['command']),spec('read_file',{'path':'string'},['path']),spec('write_file',{'path':'string','content':'string'},['path','content']),spec('http',{'url':'string','method':'string','body':'string','headers':'object'},['url','method']),spec('lattice',{'o':'number','a':'number','b':'number','source':'string','definitions':'string'},['o','a','b','source','definitions'])]
class Session:
    def __init__(self,ws): self.ws=ws; self.pending={}; self.cancel=asyncio.Event(); self.ledger=[]
    async def send(self,m): await self.ws.send(json.dumps(m))
    async def reader(self):
        try:
            async for raw in self.ws:
                m=json.loads(raw)
                if m.get('type')=='cancel': return
                f=self.pending.get(m.get('id'))
                if f and not f.done(): f.set_result(m)
        finally: self.cancel.set()
    async def request(self,name,args,task):
        args=dict(args)
        if name=='lattice':
            if not args.get('source','').strip() or not args.get('definitions','').strip(): raise ValueError('source and definitions required')
            return {'C':lattice(args['o'],args['a'],args['b']),'status':'arithmetic only'}
        if name not in {'exec','read_file','write_file','http'}: raise ValueError('unknown tool')
        if name=='write_file': args['content_b64']=base64.b64encode(args.pop('content').encode()).decode(); args['append']=False
        if name=='http':
            if args['url'] not in {x['url'] for x in task.get('mcp_servers',[])}: raise ValueError('undeclared endpoint')
            args['body_b64']=base64.b64encode(args.pop('body','').encode()).decode()
        rid=uuid.uuid4().hex; f=asyncio.get_running_loop().create_future(); self.pending[rid]=f
        start=time.monotonic(); record={'RAW_PRE':name,'PREDICT':'matching result frame','ACT':rid}; self.ledger.append(record)
        try:
            await self.send({'type':name,'id':rid,**args}); out=await f
            record.update(RAW_POST=out.get('type'),DIFF=out.get('type')!='result',VERIFY='VERIFIED_RECEIPT_ONLY' if out.get('type')=='result' else 'FAILED',LEARN='not engineering verification',elapsed_s=time.monotonic()-start)
            for k in ('content_b64','body_b64'):
                if k in out: out[k.replace('_b64','_text')]=base64.b64decode(out[k]).decode(errors='replace')[:500000]; del out[k]
            return out
        finally: self.pending.pop(rid,None)
async def solve(session,task):
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(task)}]
    async with httpx.AsyncClient(timeout=300) as client:
        for _ in range(100):
            response=await client.post(os.environ['MODEL_BASE_URL'].rstrip('/')+'/chat/completions',headers={'Authorization':'Bearer '+os.environ['MODEL_API_KEY']},json={'model':os.environ['MODEL_NAME'],'messages':messages,'tools':TOOLS,'max_tokens':16000}); response.raise_for_status(); data=response.json()
            usage=data.get('usage',{}); await session.send({'type':'usage','model':os.environ['MODEL_NAME'],'input_tokens':usage.get('prompt_tokens',0),'output_tokens':usage.get('completion_tokens',0)})
            msg=data['choices'][0]['message']; calls=msg.get('tool_calls') or []
            if not calls: return msg.get('content') or 'No summary produced.'
            messages.append({k:v for k,v in msg.items() if k in ('role','content','tool_calls')})
            for call in calls:
                try: out=await session.request(call['function']['name'],json.loads(call['function']['arguments']),task)
                except Exception as e: out={'error':type(e).__name__}
                messages.append({'role':'tool','tool_call_id':call['id'],'content':json.dumps(out)})
        return 'Step limit reached; results may be incomplete.'
async def handler(ws):
    s=Session(ws); tasks=[]
    try:
        task=json.loads(await ws.recv())
        if task.get('type')!='task' or task.get('protocol')!=1: raise ValueError('opening frame')
        reader=asyncio.create_task(s.reader()); work=asyncio.create_task(solve(s,task)); stop=asyncio.create_task(s.cancel.wait()); tasks=[reader,work,stop]
        done,_=await asyncio.wait([work,stop],timeout=max(1,task.get('limits',{}).get('agent_timeout_sec',21600)-15),return_when=asyncio.FIRST_COMPLETED)
        if work in done: result=work.result()
        else:
            work.cancel(); await asyncio.gather(work,return_exceptions=True); result='Cancelled or timed out; deliverables may be incomplete.'
        await s.send({'type':'done','final_message':result})
    except Exception as e:
        try: await s.send({'type':'error','message':type(e).__name__})
        except Exception: pass
    finally:
        for t in tasks: t.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
async def main():
    async with serve(handler,'0.0.0.0',int(os.environ.get('PORT','8080')),max_size=16*1024*1024): await asyncio.Future()
if __name__=='__main__': asyncio.run(main())
