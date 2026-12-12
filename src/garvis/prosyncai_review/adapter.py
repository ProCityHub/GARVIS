"""Read-only synthetic evidence boundary. Never writes GARVIS memory or RSI."""
import json
import math
from .bridge import BASE, candidate_report
from .coordination import coordinate, verify_report
from .core import digest

CANONICAL_REVISION = '5b9a736c984e61ffeeaacf192b1e51b653c1973d'
CANONICAL_BLOBS = {
    'AGENTS.md': '1261b6797c1b8bb48e9a878f592911bca8a3153f',
    'GOVERNANCE.md': 'fffca2bb26492ef8e00c689a77f340160b16c3ed',
    'PROCITYHUB_TRUMPET_DECREE.md': 'daac2480e6a2ae8b6b240e1e9362b2b42406b664',
}
MAX_BYTES = 16_000_000

def _require(ok, reason):
    if not ok:
        raise ValueError(reason)

def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result, 'Duplicate JSON key')
        result[key] = value
    return result

def _integer(text):
    _require(len(text) <= 128, 'Oversized integer')
    return int(text)

def _float(text):
    _require(len(text) <= 128, 'Oversized float')
    value = float(text)
    _require(math.isfinite(value), 'Nonfinite float')
    return value

def _constant(_):
    raise ValueError('Nonfinite JSON constant')

def load_json(raw):
    _require(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES, 'Invalid JSON byte size')
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                          parse_int=_integer, parse_float=_float, parse_constant=_constant)
    except (UnicodeError, RecursionError, OverflowError) as exc:
        raise ValueError('Invalid JSON encoding or complexity') from exc

def check_context(context):
    expected = {'repository':'ProCityHub/GARVIS','base_sha':BASE,
                'governance_sha':CANONICAL_REVISION,'governance_blobs':CANONICAL_BLOBS,
                'scope':'SYNTHETIC_REVIEW_ONLY'}
    _require(type(context) is dict and context == expected, 'Unreviewed context or revision drift')

def review_evidence(raw, expected_head, context, *, saved_report=None):
    """Anchor and context supplied by caller; not independently authenticated here."""
    check_context(context)
    records = load_json(raw)
    try:
        summary = candidate_report(records, expected_head, BASE)
        report = coordinate(records, expected_head, BASE)['report']
        if saved_report is not None:
            _require(verify_report(load_json(saved_report), records, expected_head, BASE), 'Saved report mismatch')
    except (TypeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        raise ValueError('Malformed synthetic evidence') from exc
    return {'status':'QUARANTINED_SYNTHETIC_REVIEW_ONLY',
            'evidence':summary,'coordination_sha256':report['report_sha256'],
            'context_sha256':digest(context),'operational_rsi_update':False,
            'memory_write':False,'external_actions':False,'protected_action_authorized':False,
            'identity_authenticated':False,'runtime_integration_verified':False}
