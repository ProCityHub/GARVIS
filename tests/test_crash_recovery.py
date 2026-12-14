"""Offline fault injection; no live service or external actions."""
import json
from pathlib import Path

import pytest

import garvis.brain_research as research
from garvis.brain_binding import HeartbeatBrainBinding
from garvis.heartbeat_kernel import HeartbeatKernel, PredictionWitnessLedger, SideEffectQueue
from garvis.knowledge_map import blob_id
from garvis.knowledge_persistence import KnowledgeLedger

ROOT = Path(__file__).resolve().parents[1] / 'src' / 'garvis'
PINS = {
    n: blob_id((ROOT / (n + '.py')).read_bytes())
    for n in ('article_xix_learning', 'article_xix_math')
}


def setup(tmp):
    return HeartbeatKernel(
        PredictionWitnessLedger(tmp / 'pred.sqlite'), SideEffectQueue(tmp / 'queue.sqlite')
    )


def close(kernel):
    kernel.prediction_ledger.close()
    kernel.side_effect_queue.close()


def run(kernel, brain, tmp, pins=PINS):
    return brain.run_offline_research(
        kernel, ROOT, 'article_xix_learning', pins, tmp / 'knowledge.sqlite'
    )


@pytest.mark.parametrize('point', ['before_knowledge_write', 'after_knowledge_write'])
def test_restart_after_result(tmp_path, monkeypatch, point):
    kernel = setup(tmp_path)
    original = KnowledgeLedger.record

    def interrupt(self, report):
        if point == 'after_knowledge_write':
            original(self, report)
        raise RuntimeError('injected interruption')

    with monkeypatch.context() as m:
        m.setattr(KnowledgeLedger, 'record', interrupt)
        with pytest.raises(RuntimeError, match='injected interruption'):
            run(kernel, HeartbeatBrainBinding(), tmp_path)
    assert kernel.prediction_ledger.db.execute('SELECT count(*) FROM results').fetchone()[0] == 1
    close(kernel)
    kernel = setup(tmp_path)
    brain = HeartbeatBrainBinding()
    # The source frontier may be read again, but the target action must not execute.
    original_read = research._read

    def guard(root, module):
        if module == 'article_xix_math':
            # Frontier selection may inspect the target as a new origin;
            # prohibit a new heartbeat instead.
            return original_read(root, module)
        return original_read(root, module)

    with monkeypatch.context() as m:
        m.setattr(kernel, 'run_cycle', lambda **kw: pytest.fail('repeated completed heartbeat'))
        m.setattr(research, '_read', guard)
        result = run(kernel, brain, tmp_path)
        assert not result['new_reports']
        assert result['history_count'] == 1
        assert result['brain_prediction'] == ('verified_import_relationship', 1.0)
        assert run(kernel, brain, tmp_path)['history_count'] == 1
    assert len(KnowledgeLedger(tmp_path / 'knowledge.sqlite').recover()) == 1
    assert sum(
        brain.engine.effects['offline_source_research:' + result['research_scope']].values()
    ) == 1
    assert not result['rsi_updated']
    close(kernel)


def test_interrupted_prediction_not_promoted(tmp_path, monkeypatch):
    kernel = setup(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(
            kernel.prediction_ledger, 'append_result',
            lambda *a: (_ for _ in ()).throw(RuntimeError('injected result interruption')),
        )
        with pytest.raises(RuntimeError):
            run(kernel, HeartbeatBrainBinding(), tmp_path)
    close(kernel)
    kernel = setup(tmp_path)
    result = run(kernel, HeartbeatBrainBinding(), tmp_path)
    assert not result['new_reports'] and not result['knowledge']
    row = KnowledgeLedger(tmp_path / 'knowledge.sqlite').recover()[0]
    assert row['outcome'] == 'AMBIGUOUS' and row['raw_post'] is None
    assert row['recovery_status'] == 'INTERRUPTED_NO_RESULT'
    assert result['brain_prediction'] == (None, 0.0)
    close(kernel)


@pytest.mark.parametrize('kind', ['prediction_hash', 'result_disagreement', 'duplicate_result'])
def test_recovery_rejects_inconsistent_evidence(tmp_path, kind):
    kernel = setup(tmp_path)
    run(kernel, HeartbeatBrainBinding(), tmp_path)
    db = kernel.prediction_ledger.db
    if kind == 'prediction_hash':
        db.execute("UPDATE frozen_predictions SET payload_sha256='bad'")
    elif kind == 'result_disagreement':
        payload = json.loads(db.execute('SELECT payload_json FROM results').fetchone()[0])
        payload['verification']['research_outcome'] = 'FAILED'
        db.execute('UPDATE results SET payload_json=?', (json.dumps(payload),))
    else:
        db.execute(
            "INSERT INTO results SELECT 'duplicate',prediction_id,payload_json,"
            "recorded_at FROM results"
        )
    db.commit()
    with pytest.raises(ValueError):
        run(kernel, HeartbeatBrainBinding(), tmp_path)
    close(kernel)


def test_missing_knowledge_rebuilt_from_original(tmp_path):
    kernel = setup(tmp_path)
    run(kernel, HeartbeatBrainBinding(), tmp_path)
    first = KnowledgeLedger(tmp_path / 'knowledge.sqlite').recover()
    (tmp_path / 'knowledge.sqlite').unlink()
    result = run(kernel, HeartbeatBrainBinding(), tmp_path)
    assert not result['new_reports']
    assert KnowledgeLedger(tmp_path / 'knowledge.sqlite').recover() == first
    close(kernel)


@pytest.mark.parametrize('expected', ['FAILED', 'AMBIGUOUS'])
def test_interrupted_negative_result_stays_negative(tmp_path, monkeypatch, expected):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'a.py').write_text('from .b import absent\n')
    (source / 'b.py').write_text('present = 1\n')
    pins = {n: blob_id((source / (n + '.py')).read_bytes()) for n in ('a', 'b')}
    if expected == 'AMBIGUOUS':
        pins['b'] = '0' * 40
    kernel = setup(tmp_path)

    def crash(*args):
        raise RuntimeError('injected callback interruption')

    with monkeypatch.context() as m:
        m.setattr(KnowledgeLedger, 'record', crash)
        with pytest.raises(RuntimeError):
            HeartbeatBrainBinding().run_offline_research(
                kernel, source, 'a', pins, tmp_path / 'knowledge.sqlite'
            )
    close(kernel)
    kernel = setup(tmp_path)
    brain = HeartbeatBrainBinding()
    report = brain.run_offline_research(kernel, source, 'a', pins, tmp_path / 'knowledge.sqlite')
    record = KnowledgeLedger(tmp_path / 'knowledge.sqlite').recover()[0]
    assert record['outcome'] == expected and record['raw_post'] is not None
    assert not report['new_reports'] and not report['knowledge']
    assert report['brain_prediction'] == (None, 0.0)
    assert not report['rsi_updated']
    close(kernel)
