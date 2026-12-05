"""Synthetic organ routing. Architect: Adrien D. Thomas / ProCityHub.
Routes describe responsibilities, not permission or verified organ execution.
"""
from types import MappingProxyType
from .directive666_organs import ORGANS, next_stage

ROUTES = MappingProxyType({
    'RAW_PRE': ('integumentary', 'digestive', 'respiratory'),
    'PREDICT': ('skeletal', 'endocrine'),
    'ACT': ('muscular',),
    'RAW_POST': ('integumentary',),
    'DIFF': ('immune_lymphatic',),
    'VERIFY': ('immune_lymphatic',),
    'LEARN': ('urinary',),
})


def route(stage, history, payload):
    """Validate synthetic signal boundaries and return intended recipients."""
    if next_stage(history) != stage or stage not in ROUTES:
        raise ValueError('unexpected stage')
    if not isinstance(payload, dict):
        raise ValueError('signal must be a mapping')
    if stage == 'ACT' and payload.get('executed') is not False:
        raise ValueError('synthetic action must not execute')
    if stage == 'RAW_POST' and payload.get('observed') is not False:
        raise ValueError('synthetic observation cannot claim acquisition')
    if stage in ('VERIFY', 'LEARN') and payload.get('status') != 'AMBIGUOUS':
        raise ValueError('synthetic evidence remains ambiguous')
    recipients = ('nervous', 'cardiovascular') + ROUTES[stage]
    if not all(name in ORGANS for name in recipients):
        raise ValueError('unknown organ')
    return recipients
