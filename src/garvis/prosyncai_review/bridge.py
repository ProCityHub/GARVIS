"""Offline candidate evidence export. No remote or operational ledger writes."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from .core import STAGES, digest, validate_event, predict, coherence, learn

BASE = 'c17948362dd034cb3b7bc36be3b696122e4330fe'
PRODUCT = 'ProSyncAI Cybersecurity'
HEX = re.compile(r'[0-9a-f]{64}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def candidate_report(records, expected_head, base_sha=BASE):
    require(base_sha == BASE, 'Unreviewed GARVIS base')
    require(type(expected_head) is str and HEX.fullmatch(expected_head), 'Expected SHA-256 anchor required')
    require(type(records) is list and 0 < len(records) <= 7000, 'Invalid record count')
    from .schema import inspect
    state=inspect(records,expected_head=expected_head)
    return {'schema':'prosyncai.synthetic-evidence-candidate.v2','product':PRODUCT,'creator':'Adrien D. Thomas','garvis_reviewed_base':BASE,'head_sha256':state['head_sha256'],'records':state['records'],'episodes':state['episodes'],'verdicts':state['verdicts'],'aborted_episodes':state['aborted_episodes'],'classification':'SYNTHETIC_ONLY','operational_rsi_update':False,'external_actions':False,'ingestion_authorized':False,'evidence_authenticity':'NOT_ESTABLISHED','status':'LOCAL_CANDIDATE_ONLY'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('export', type=Path)
    p.add_argument('--expected-head', required=True)
    p.add_argument('--base-sha', default=BASE)
    args = p.parse_args()
    try:
        require(args.export.stat().st_size <= 16_000_000, 'Export too large')
        print(json.dumps(candidate_report(json.loads(args.export.read_text()), args.expected_head, args.base_sha), indent=2))
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError) as exc:
        p.exit(1, f'Candidate refused: {exc}\n')

if __name__ == '__main__':
    main()
