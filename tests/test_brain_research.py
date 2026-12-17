from pathlib import Path

from garvis.brain_binding import HeartbeatBrainBinding
from garvis.heartbeat_kernel import HeartbeatKernel, PredictionWitnessLedger, SideEffectQueue, _hash
from garvis.knowledge_map import blob_id
from garvis.knowledge_persistence import KnowledgeLedger

ROOT = Path(__file__).resolve().parents[1] / 'src' / 'garvis'


def make_kernel(path):
    return HeartbeatKernel(
        PredictionWitnessLedger(path / 'predictions.sqlite'),
        SideEffectQueue(path / 'effects.sqlite'),
    )


def close(kernel):
    kernel.prediction_ledger.close()
    kernel.side_effect_queue.close()


def test_brain_heartbeat_resume(tmp_path):
    names = [
        'brain_research', 'recursive_research', 'article_xix_learning', 'article_xix_math',
        'knowledge_persistence', 'knowledge_map', 'heartbeat_kernel',
    ]
    pins = {n: blob_id((ROOT / (n + '.py')).read_bytes()) for n in names}
    ledger = tmp_path / 'knowledge.sqlite'
    kernel = make_kernel(tmp_path)
    brain = HeartbeatBrainBinding()
    a = brain.run_offline_research(kernel, ROOT, 'brain_research', pins, ledger, max_steps=1)
    assert len(a['new_reports']) == 1 and a['new_reports'][0]['outcome'] == 'VERIFIED_SOURCE'
    assert a['brain_prediction'] == ('verified_import_relationship', 1.0)
    first = a['new_reports'][0]
    assert _hash(first['prediction']) == first['prediction_sha256']
    assert kernel.prediction_ledger.db.execute(
        'SELECT count(*) FROM frozen_predictions'
    ).fetchone()[0] == 1
    assert kernel.side_effect_queue.pending_count() == 0
    close(kernel)
    kernel = make_kernel(tmp_path)
    brain = HeartbeatBrainBinding()
    b = brain.run_offline_research(kernel, ROOT, 'brain_research', pins, ledger, max_steps=64)
    assert (
        b['history_count'] > 1 and b['new_reports']
        and first['cycle_id'] not in {x['cycle_id'] for x in b['new_reports']}
    )
    assert any(
        x['origin'] == 'article_xix_learning' and x['target'] == 'article_xix_math'
        for x in b['new_reports']
    )
    c = brain.run_offline_research(kernel, ROOT, 'brain_research', pins, ledger, max_steps=64)
    assert not c['new_reports'] and c['history_count'] == b['history_count']
    action = 'offline_source_research:' + b['research_scope']
    assert sum(brain.engine.effects[action].values()) == sum(
        r['outcome'] == 'VERIFIED_SOURCE' for r in KnowledgeLedger(ledger).recover()
    )
    assert brain.checkpoint()['verified_cycles'] == 0
    assert kernel.side_effect_queue.pending_count() == 0
    assert not c['rsi_updated']
    close(kernel)


def test_bad_pin_is_preserved(tmp_path):
    kernel = make_kernel(tmp_path)
    brain = HeartbeatBrainBinding()
    p = tmp_path / 'knowledge.sqlite'
    pins = {
        'article_xix_learning': blob_id((ROOT / 'article_xix_learning.py').read_bytes()),
        'article_xix_math': '0' * 40,
    }
    result = brain.run_offline_research(kernel, ROOT, 'article_xix_learning', pins, p)
    assert result['new_reports'][0]['outcome'] == 'AMBIGUOUS'
    assert not result['knowledge'] and result['brain_prediction'] == (None, 0.0)
    assert len(KnowledgeLedger(p).recover()) == 1
    close(kernel)


def test_missing_declaration_preserved(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'a.py').write_text('from .b import missing\n')
    (source / 'b.py').write_text('present=1\n')
    pins = {n: blob_id((source / (n + '.py')).read_bytes()) for n in ('a', 'b')}
    kernel = make_kernel(tmp_path)
    brain = HeartbeatBrainBinding()
    result = brain.run_offline_research(kernel, source, 'a', pins, tmp_path / 'knowledge.sqlite')
    assert result['new_reports'][0]['outcome'] == 'FAILED' and not result['knowledge']
    assert result['brain_prediction'] == (None, 0.0)
    close(kernel)
