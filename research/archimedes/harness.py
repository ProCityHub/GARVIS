"""Model loop for the GARVIS ARCHIMEDES PLE harness."""
import json
import os

import httpx

SYSTEM='Use OAB and Hypercube Heartbeat: RAW_PRE, PREDICT, ACT, RAW_POST, DIFF, VERIFY, LEARN. Inspect inputs, freeze predictions before actions, verify units and calculations, write required deliverables early. Never fabricate values or evidence. Use only authorized task tools. Lattice C=O*A^alpha*B^beta only with defined positive measured inputs. Do not claim consciousness. No task data retained between sessions. Report actual deliverables and limitations.'
def spec(name, fields, required):
    return dict(type='function',function=dict(name=name,description={'exec':'Execute shell command in task container','read_file':'Read task file','write_file':'Write UTF-8 task file','http':'Call declared MCP endpoint','lattice':'Calculate canonical Lattice Law from measured inputs'}[name],parameters=dict(type='object',properties={k:dict(type=v) for k,v in fields.items()},required=required)))
TOOLS=[spec('exec',{'command':'string','timeout_sec':'integer'},['command']),spec('read_file',{'path':'string'},['path']),spec('write_file',{'path':'string','content':'string'},['path','content']),spec('http',{'url':'string','method':'string','body':'string','headers':'object'},['url','method']),spec('lattice',{'o':'number','a':'number','b':'number','source':'string','definitions':'string'},['o','a','b','source','definitions'])]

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
