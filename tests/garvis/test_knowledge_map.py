from pathlib import Path

from garvis.knowledge_map import investigate

ROOT = Path(__file__).resolve().parents[2] / 'src' / 'garvis'
PINNED = {
    'body_brain_evaluator': 'f7ba5e03d47208a263160038d81b7c944d6d3797',
    'article_xix_math': 'f5a1889865fa4480aed748f77267e92fd7d2846f',
}


def test_real_relationship():
    result = investigate(ROOT, 'body_brain_evaluator', 'article_xix_math', PINNED)
    assert result['status'] == 'VERIFIED_SOURCE'
    assert {x['symbol'] for x in result['knowledge']} == {
        'ALPHA', 'BETA', 'Measurement', 'lattice_law',
    }
    assert not result['rsi_updated']
    assert list(result['latency_ns']) == [
        'RAW_PRE', 'PREDICT', 'ACT', 'RAW_POST', 'DIFF', 'VERIFY', 'LEARN',
    ]


def test_wrong_pin():
    result = investigate(
        ROOT, 'body_brain_evaluator', 'article_xix_math',
        {**PINNED, 'article_xix_math': 'wrong'},
    )
    assert result['status'] == 'AMBIGUOUS' and not result['knowledge']


def test_missing_target(tmp_path):
    (tmp_path / 'body_brain_evaluator.py').write_bytes(
        (ROOT / 'body_brain_evaluator.py').read_bytes()
    )
    result = investigate(tmp_path, 'body_brain_evaluator', 'article_xix_math', PINNED)
    assert result['status'] == 'AMBIGUOUS' and not result['knowledge']
