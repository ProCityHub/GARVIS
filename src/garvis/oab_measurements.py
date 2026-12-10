"""Experimental OAB measurement contract; Adrien D. Thomas / ProCityHub.

These operational definitions are hypotheses, not canonical redefinitions.
Legacy risk, background and support estimates are not measurements here.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from .article_xix_math import Measurement, lattice_law

DEFINITIONS = {
    'observer': 'independently confirmed observations / audited observations',
    'actor': 'independently verified correct executions / audited executions',
    'bridge': 'independently confirmed aligned prediction-observation pairs / audited pairs',
}
PROTOCOL = 'experimental-oab-count-ratios-v1'


@dataclass(frozen=True)
class CountEvidence:
    role: str
    numerator: int
    denominator: int
    source: str
    observed_at: str
    scope: str
    protocol: str

    def __post_init__(self):
        if self.role not in DEFINITIONS:
            raise ValueError('unknown OAB role')
        if type(self.numerator) is not int or type(self.denominator) is not int:
            raise ValueError('counts must be integers, not booleans')
        if not 0 <= self.numerator <= self.denominator:
            raise ValueError('invalid counts')
        for field in (self.source, self.observed_at, self.scope):
            if not isinstance(field, str) or not field.strip():
                raise ValueError('explicit provenance and scope required')
        if self.protocol != PROTOCOL:
            raise ValueError('unexpected measurement protocol')
        if datetime.fromisoformat(self.observed_at).utcoffset() is None:
            raise ValueError('observation timestamp requires an offset')


@dataclass(frozen=True)
class OABResult:
    status: str
    reason: str
    coherence: float | None
    evidence: tuple[CountEvidence, ...]
    measurements: tuple[tuple[str, Measurement], ...]


def measure_oab(*, observer: CountEvidence | None, actor: CountEvidence | None,
                bridge: CountEvidence | None) -> OABResult:
    """Evaluate caller-supplied audited counts; does not attest their truth.

    No imputation, epsilon floor, authorization or learning side effect.
    Zero ratios are recorded but outside the canonical positive domain.
    """
    inputs = {'observer': observer, 'actor': actor, 'bridge': bridge}
    records = tuple(v for v in inputs.values() if v is not None)
    for role, record in inputs.items():
        if record is not None and (not isinstance(record, CountEvidence) or record.role != role):
            raise ValueError('measurement role mismatch')
    if len({r.scope for r in records}) > 1:
        raise ValueError('measurement scopes differ')
    if len(records) != 3:
        return OABResult('NO_RESONANT_ESTIMATE', 'missing role', None, records, ())
    if any(r.denominator == 0 for r in records):
        return OABResult('NO_RESONANT_ESTIMATE', 'no audited samples', None, records, ())
    if any(r.numerator == 0 for r in records):
        return OABResult('NO_RESONANT_ESTIMATE', 'zero outside positive domain', None, records, ())
    measurements = tuple((r.role, Measurement(
        r.numerator / r.denominator, DEFINITIONS[r.role], 'dimensionless fraction',
        r.source, r.observed_at)) for r in records)
    values = dict(measurements)
    coherence = lattice_law(values['observer'], values['actor'], values['bridge'])
    return OABResult('HYPOTHESIS_UNDER_TEST', 'arithmetic only; evidence not independently attested',
                     coherence, records, measurements)
