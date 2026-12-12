"""In-process synthetic-only coordination. No network, executor or live ingestion."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from types import MappingProxyType
from time import perf_counter_ns
from datetime import datetime, timezone
from .bridge import BASE, PRODUCT, candidate_report
from .core import canonical, digest

CREATOR = 'Adrien D. Thomas'
# Fixed local policy; role names are labels, not authenticated principals.
ROUTES = (
    ('SENTINEL', 'AEGIS', 'SYNTHETIC_OBSERVATIONS'),
    ('AEGIS', 'THANOS', 'LOCAL_REVIEW_PROPOSAL'),
    ('THANOS', 'GENESIS_X', 'SIMULATION_POLICY_DECISION'),
    ('GENESIS_X', 'MEMORI', 'SYNTHETIC_KNOWLEDGE_CANDIDATE'),
    ('MEMORI', 'GARVIS', 'CANDIDATE_RECEIPT'),
)
CAPABILITIES = MappingProxyType({
    'SENTINEL': ('summarize_synthetic',), 'AEGIS': ('propose_local_review',),
    'THANOS': ('evaluate_local_policy',), 'GENESIS_X': ('validate_candidate',),
    'MEMORI': ('format_candidate',), 'GARVIS': ('present_local_report',),
})
ACTIONS = MappingProxyType({
    'SENTINEL': 'summarize_synthetic', 'AEGIS': 'propose_local_review',
    'THANOS': 'evaluate_local_policy', 'GENESIS_X': 'validate_candidate',
    'MEMORI': 'format_candidate',
})
HEX = re.compile(r'[0-9a-f]{64}')


def registry():
    return {role: {'role': role, 'creator': CREATOR, 'product': PRODUCT,
                   'capabilities': list(caps), 'scope': 'SYNTHETIC_ONLY',
                   'consciousness': 'NOT_ESTABLISHED', 'external_actions': False,
                   'operational_ingestion': False} for role, caps in CAPABILITIES.items()}


def permits(role, capability, scope):
    """Local reference policy only; no live THANOS grant or authentication."""
    return (type(role) is str and type(capability) is str and type(scope) is str
            and scope == 'SYNTHETIC_ONLY' and capability in CAPABILITIES.get(role, ()))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _snapshot(records, anchor, base):
    _require(type(records) is list and 0 < len(records) <= 7000, 'Invalid records')
    encoded = canonical(records)
    _require(len(encoded.encode()) <= 16_000_000, 'Evidence exceeds size bound')
    frozen = json.loads(encoded)
    summary = candidate_report(frozen, anchor, base)
    return frozen, summary


def _payloads(records, summary):
    verdicts = summary['verdicts']
    signals = Counter(s for r in records if r['body']['stage'] == 'RAW_PRE'
                      for s in r['body']['payload']['signals'])
    raw = {'records': summary['records'], 'episodes': summary['episodes'],
           'signals': dict(sorted(signals.items())), 'verdicts': verdicts,
           'aborted_episodes': summary['aborted_episodes']}
    proposal = {'action': 'LOCAL_REPORT_ONLY', 'scope': 'SYNTHETIC_ONLY',
                'review_recommended': bool(signals or verdicts['FAIL'] or verdicts['AMBIGUOUS'] or summary['aborted_episodes'])}
    policy = {'decision': 'ALLOW_LOCAL_REPORT_ONLY', 'external_actions': False,
              'operational_ingestion': False, 'live_thanos_authorization': False,
              'proposal_sha256': digest(proposal)}
    candidate = {'schema': 'prosyncai.memori-candidate.v1', 'evidence': summary,
                 'observations': raw, 'policy_sha256': digest(policy),
                 'status': 'QUARANTINED_SYNTHETIC_CANDIDATE', 'operational_rsi_update': False,
                 'memory_write': False, 'authenticity': 'NOT_ESTABLISHED'}
    receipt = {'candidate_sha256': digest(candidate), 'status': 'FORMATTED_NOT_INGESTED',
               'memory_write': False, 'external_actions': False}
    return (raw, proposal, policy, candidate, receipt)


def _messages(records, summary):
    previous = '0' * 64
    messages = []
    for seq, ((sender, recipient, kind), payload) in enumerate(zip(ROUTES, _payloads(records, summary)), 1):
        _require(permits(sender, ACTIONS[sender], 'SYNTHETIC_ONLY'), 'Local role denied')
        body = {'seq': seq, 'sender': sender, 'recipient': recipient, 'kind': kind,
                'scope': 'SYNTHETIC_ONLY', 'anchor': summary['head_sha256'],
                'previous_sha256': previous, 'payload': payload}
        previous = digest(body)
        messages.append({'body': body, 'sha256': previous})
    return messages


def coordinate(records, expected_head, base_sha=BASE):
    """Pure local report; caller supplies a separately trusted anchor."""
    start = perf_counter_ns()
    frozen, summary = _snapshot(records, expected_head, base_sha)
    checked = perf_counter_ns()
    messages = _messages(frozen, summary)
    built = perf_counter_ns()
    result = {'schema': 'prosyncai.coordination.v1', 'product': PRODUCT, 'creator': CREATOR,
              'registry': registry(), 'base': base_sha, 'messages': messages,
              'head_sha256': messages[-1]['sha256'], 'classification': 'SYNTHETIC_ONLY',
              'operational_rsi_update': False, 'memory_write': False, 'external_actions': False,
              'authentication': 'NOT_ESTABLISHED', 'runtime_integration': 'NOT_ESTABLISHED'}
    result['report_sha256'] = digest(result)
    done = perf_counter_ns()
    return {'report': result, 'measurement': {'utc': datetime.now(timezone.utc).isoformat(),
            'validate_ns': checked-start, 'coordinate_ns': built-checked,
            'finalize_ns': done-built, 'total_ns': done-start}}


def verify_report(report, records, expected_head, base_sha=BASE):
    """Recompute semantics against the supplied evidence, not just message hashes."""
    try:
        if type(report) is not dict:
            return False
        encoded = canonical(report)
        if len(encoded.encode()) > 16_000_000:
            return False
        return encoded == canonical(coordinate(records, expected_head, base_sha)['report'])
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('export', type=Path)
    p.add_argument('--expected-head', required=True)
    p.add_argument('--base-sha', default=BASE)
    a = p.parse_args()
    try:
        with a.export.open('rb') as f:
            data = f.read(16_000_001)
        _require(len(data) <= 16_000_000, 'Export too large')
        print(json.dumps(coordinate(json.loads(data), a.expected_head, a.base_sha), indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError, RecursionError) as exc:
        p.exit(1, f'Coordination refused: {exc}\n')

if __name__ == '__main__':
    main()
