import asyncio,json,unittest
from unittest.mock import patch
from websockets.asyncio.server import serve
from websockets.asyncio.client import connect
from serve import handler
class Protocol(unittest.IsolatedAsyncioTestCase):
    async def test_roundtrip(self):
        async def fake(s,t):
            r=await s.request('write_file',{'path':'/app/hello.txt','content':'hello'},t); self.assertTrue(r['ok']); return 'done'
        with patch('serve.solve',fake):
            async with serve(handler,'127.0.0.1',0) as server:
                async with connect(f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}') as ws:
                    await ws.send(json.dumps({'type':'task','protocol':1,'instruction':'mock'})); req=json.loads(await ws.recv()); self.assertEqual(req['content_b64'],'aGVsbG8='); await ws.send(json.dumps({'type':'result','id':req['id'],'ok':True})); self.assertEqual(json.loads(await ws.recv())['type'],'done')
    async def test_cancel(self):
        async def fake(s,t): await asyncio.sleep(100)
        with patch('serve.solve',fake):
            async with serve(handler,'127.0.0.1',0) as server:
                async with connect(f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}') as ws:
                    await ws.send(json.dumps({'type':'task','protocol':1,'instruction':'mock'})); await ws.send(json.dumps({'type':'cancel'})); self.assertEqual(json.loads(await ws.recv())['type'],'done')
