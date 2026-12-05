"""Directive 666 organ contracts. Architect: Adrien D. Thomas / ProCityHub.
Declarative registry only; no execution authority or external dependencies.
"""
from dataclasses import dataclass
from types import MappingProxyType

@dataclass(frozen=True)
class Organ:
    name: str
    roles: tuple[str, ...]
    input: str
    output: str
    failure: str

ORGANS = MappingProxyType({o.name: o for o in (
    Organ('integumentary', ('O',), 'source material', 'scoped raw observation', 'unknown source or scope'),
    Organ('skeletal', ('B',), 'schema and version', 'interface contract', 'incompatible version'),
    Organ('muscular', ('A',), 'authorized command', 'action receipt', 'missing authorization or partial execution'),
    Organ('nervous', ('O','A','B'), 'cycle record', 'routed record', 'missing or out-of-order stage'),
    Organ('endocrine', ('B',), 'authorized settings', 'scoped configuration', 'expired setting'),
    Organ('cardiovascular', ('B',), 'event', 'delivery receipt', 'missing receipt'),
    Organ('immune_lymphatic', ('O','B'), 'questionable evidence', 'review record', 'unresolved contradiction'),
    Organ('respiratory', ('O',), 'dependency and capacity reading', 'resource observation', 'degraded capacity'),
    Organ('digestive', ('O','B'), 'source document', 'provenance-linked extraction', 'parse uncertainty'),
    Organ('urinary', ('A','B'), 'retention policy and storage state', 'retention receipt', 'evidence retention conflict'),
    Organ('reproductive', ('A','B'), 'authorized release specification', 'release manifest', 'missing release authorization'),
)})

STAGES = ('RAW_PRE','PREDICT','ACT','RAW_POST','DIFF','VERIFY','LEARN')

def next_stage(history):
    """Validate a stage prefix; return next expected stage or None on closure."""
    history = tuple(history)
    if len(history) > len(STAGES) or history != STAGES[:len(history)]:
        raise ValueError('invalid heartbeat stage history')
    return STAGES[len(history)] if len(history) < len(STAGES) else None
