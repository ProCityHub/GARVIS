"""Native body socket candidate. Architect: Adrien D. Thomas / ProCityHub.
Only explicit synthetic OAB requests are supported; no action authority.
"""
from .directive666_runtime import simulate
from .directive666_math import positive


def think(envelope, *, ledger):
    """Local candidate interface; caller owns ledger and authentication."""
    if not isinstance(envelope, dict):
        raise ValueError('envelope must be an object')
    request_id = envelope.get('request_id')
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError('request_id required')
    response = {'request_id': request_id, 'brain': 'GENESIS_X_PROTOTYPE',
                'execution_authorized': False, 'output': None}
    if envelope.get('requested_capability') != 'SYNTHETIC_OAB':
        return {**response, 'status': 'NOT_IMPLEMENTED'}
    if set(envelope) - {'request_id', 'requested_capability', 'inputs'}:
        return {**response, 'status': 'REFUSED'}
    inputs = envelope.get('inputs')
    if not isinstance(inputs, dict) or set(inputs) != {'observer', 'actor', 'bridge'}:
        return {**response, 'status': 'REFUSED'}
    if ledger is None or not all(positive(value) for value in inputs.values()):
        return {**response, 'status': 'REFUSED'}
    output = simulate(**inputs, ledger=ledger, cycle=request_id)
    return {**response, 'status': 'OK', 'output': output}
