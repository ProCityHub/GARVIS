"""Offline research frontier proposals — Adrien D. Thomas / ProCityHub.
Proposals never expand approved scope or authorize a read.
"""
from dataclasses import dataclass


def propose_frontier(reports, pins):
    """Use only verified source observations; no filesystem or network access."""
    proposals = {}
    for report in reports:
        if report.get('outcome') != 'VERIFIED_SOURCE':
            continue
        for origin, observation in ((report['origin'], report['raw_pre']),
                                    (report.get('target'), report.get('raw_post'))):
            if (origin not in pins or not isinstance(observation, dict)
                    or observation.get('blob') != pins[origin] or 'error' in observation):
                continue
            for target, symbols in observation.get('imports', {}).items():
                if target not in pins and target.isidentifier() and symbols:
                    key = (origin, target)
                    proposals[key] = {'origin': origin, 'target': target,
                                      'symbols': sorted(set(symbols)),
                                      'source_blob': observation['blob'],
                                      'prediction_sha256': report['prediction_sha256'],
                                      'status': 'PROPOSED_UNVERIFIED',
                                      'requires_scope_approval': True}
    return [proposals[key] for key in sorted(proposals)]


@dataclass
class FrontierSession:
    """Process-local idle policy. Recheck on explicit restart, not every tick."""
    exhausted: bool = False

    def observe_tick(self, result):
        if not result['new_reports']:
            self.exhausted = True
        return self.exhausted
