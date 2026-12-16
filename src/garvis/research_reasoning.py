"""Proposal-only research prioritization — Adrien D. Thomas / ProCityHub.
Coverage is a measured count, not entropy, intelligence or an authority grant.
"""
from collections import defaultdict


def rank_questions(proposals, reports):
    """Rank unresolved symbol declarations by potential unique coverage per target read."""
    resolved = {(r['origin'], r['target'], e['symbol']) for r in reports
                if r['outcome'] == 'VERIFIED_SOURCE' for e in r['knowledge']}
    targets = defaultdict(set)
    for p in proposals:
        if p.get('status') != 'PROPOSED_UNVERIFIED' or p.get('requires_scope_approval') is not True:
            raise ValueError('proposal provenance required')
        for s in p['symbols']:
            key = (p['origin'], p['target'], s)
            if key not in resolved:
                targets[p['target']].add(key)
    return sorted([{'target': target, 'potential_coverage': len(edges),
                    'edges': sorted(edges), 'status': 'PROPOSED_UNVERIFIED',
                    'requires_scope_approval': True}
                   for target, edges in targets.items()],
                  key=lambda r: (-r['potential_coverage'], r['target']))


def realized_coverage(question, reports):
    verified = {(r['origin'], r['target'], e['symbol']) for r in reports
                if r['outcome'] == 'VERIFIED_SOURCE' for e in r['knowledge']}
    return len(set(map(tuple, question['edges'])) & verified)
