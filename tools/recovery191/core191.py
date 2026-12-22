import ast, json, hashlib, sqlite3, sys, tempfile, unittest
from contextlib import closing
from pathlib import Path
from typing import Any
from datetime import datetime,timezone
ROOT=Path(sys.argv.pop(1)).resolve()
sys.path.insert(0,str(ROOT/'src'))
import garvis
if not hasattr(garvis,"__version__"): garvis.__version__="fixture"
from garvis.episodes.filer import EpisodeFiler
from garvis.memory_lifecycle import MemoryStore
def extract(name,keep):
    tree=ast.parse((ROOT/name).read_text())
    tree.body=[n for n in tree.body if getattr(n,'name',None) in keep or isinstance(n,ast.Assign) and n.targets[0].id in keep]
    exec(compile(tree,name,'exec'),globals())
extract('genesis_shared_runtime_120.py',{'governance','GOVERNANCE_HASH','sha'})
policy=dict(globals())
policy['governance']=type(governance)(governance.__code__,policy)
extract('genesis_cognitive_runtime_121.py',{'encode','sha'})
extract('genesis_mathematical_runtime_136.py',{'PersistentCognition','STAGES'})
class Tests(unittest.TestCase):
 def setUp(self):
    t=tempfile.TemporaryDirectory()
    self.addCleanup(t.cleanup)
    self.d=Path(t.name)
 def test_replay(self):
    f=EpisodeFiler(self.d/'episodes')
    store=MemoryStore(self.d/'m.db')
    self.addCleanup(store.connection.close)
    kw=dict(source='test',source_time=None,units='1',producing_component='fixture')
    for name in ['raw_pre','predict','act','raw_post','diff']:
        last=getattr(f,'append_'+name)('c1',body={'v':1},**kw)
    f.append_verify('c1',outcome='AMBIGUOUS',body={},**kw)
    with self.assertRaises(ValueError):store.remember_episode(f,'c1')
    f.append_learn('c1',previous=None,coherence=None,claim=None,memory_ref='fixture',**kw)
    store.remember_episode(f,'c1')
    originals=f.committed_records('c1')
    f.append_correction('c1','DIFF',corrects=last['record_id'],body={'v':2},**kw)
    f=EpisodeFiler(self.d/'episodes')
    self.assertEqual(f.latest_committed_stage('c1'),'LEARN')
    one=store.remember_episode(f,'c1')
    two=store.remember_episode(f,' c1 ')
    self.assertEqual(one.content,two.content)
    old=json.loads(one.content)
    old['outcome']=old.pop('assessment_outcome')
    raw=json.dumps(old,sort_keys=True,separators=(',',':'))
    from garvis.memory_lifecycle import _digest
    with store.connection as db:
        db.execute('update memories set content=?,content_hash=? where id=?',(raw,_digest(raw),one.id))
    new=store.remember_episode(f,'c1')
    self.assertEqual((new.id,new.content),(one.id,one.content))
    self.assertEqual(db.execute('select previous_content from episode_receipt_history where memory_id=?',(one.id,)).fetchone()[0],raw)
    self.assertIn('idx_native_receipt_lookup',[r[1] for r in db.execute('pragma index_list(memories)')])
    self.assertEqual(originals,f.committed_records('c1')[:7])
 def test_pending(self):
    global DATABASE
    DATABASE=self.d/'db'
    runtime=object.__new__(PersistentCognition)
    code=ast.parse((ROOT/'genesis_cognitive_runtime_121.py').read_text())
    schema=next(x.value for x in ast.walk(code) if isinstance(x,ast.Constant) and isinstance(x.value,str) and 'CREATE TABLE predictions' in x.value)
    with closing(sqlite3.connect(DATABASE)) as db:
        db.executescript(schema)
        raw=encode([dict(stage='RAW_PRE',payload={'organ':'cube','creator':'Adrien D. Thomas','constitutional_check':True}),dict(stage='PREDICT',payload={'expected':8})])
        db.execute('insert into predictions values(?,?,?)',('abc',raw,sha(raw)))
        db.commit()
        with self.assertRaisesRegex(RuntimeError,'Unresolved'):runtime.beat('constitution')
        with self.assertRaises(ValueError):runtime.retire_interrupted("abc","wrong")
        self.assertEqual(runtime.inspect()["pending"],[("abc",)])
        runtime.retire_interrupted('abc',sha(raw))
        self.assertEqual(runtime.inspect()['pending'],[])
        self.assertEqual(db.execute('select payload from predictions').fetchone()[0],raw)
        self.assertEqual(runtime.inspect()['counts']['accepted'],0)
        with self.assertRaises(ValueError):runtime.retire_interrupted('abc',sha(raw))
        runtime.constitution_check=lambda:False
        with self.assertRaises(PermissionError):runtime.beat('constitution')
 def test_policy(self):
    path='PCH-LATTICE-SOVEREIGNTY-001.json'
    policy['ROOT']=self.d
    source=(ROOT/path).read_bytes()
    (self.d/path).write_bytes(source)
    policy['governance']()
    (self.d/path).write_bytes(source+b' ')
    with self.assertRaises((AssertionError,ValueError)):policy['governance']()
unittest.main()
