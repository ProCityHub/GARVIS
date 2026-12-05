"""Local JSON body transport. Architect: Adrien D. Thomas / ProCityHub.
No network, external inference, or action authorization.
"""
import argparse
import json
import sys
from .directive666_body import think
from .directive666_ledger import Ledger

MAX_REQUEST_BYTES = 65536


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', required=True, help='Trusted local SQLite path')
    args = parser.parse_args(argv)
    ledger = None
    try:
        raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError('request too large')
        envelope = json.loads(raw)
        ledger = Ledger(args.ledger)
        response = think(envelope, ledger=ledger)
        print(json.dumps(response, allow_nan=False))
        return 0 if response['status'] == 'OK' else 1
    except Exception:
        print(json.dumps({'status': 'REFUSED', 'execution_authorized': False,
                          'output': None, 'reason': 'INVALID_OR_FAILED_REQUEST'}))
        return 1
    finally:
        if ledger is not None:
            ledger.close()


if __name__ == '__main__':
    raise SystemExit(main())
