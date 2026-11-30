"""ARCHIMEDES PLE adapter prototype — Adrien D. Thomas / ProCityHub."""
import asyncio, json, os, base64, uuid, time
from websockets.asyncio.server import serve
from archimedes import lattice
from harness import solve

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
        args.pop('type', None)
        args.pop('id', None)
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
