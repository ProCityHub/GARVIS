"""Bounded source-only research through the existing Brain and heartbeat.
Adrien D. Thomas / ProCityHub. No external execution or live RSI updates.
"""
from __future__ import annotations

import ast
import json
from hashlib import sha256
from pathlib import Path
from time import time_ns

from .heartbeat_kernel import CycleStatus, _hash
from .knowledge_map import assignment_names, blob_id
from .knowledge_persistence import KnowledgeLedger
from .recursive_research import canonical


def _read(root, module):
    result = {'module': module, 'observed_at_ns': time_ns()}
    try:
        path = root / (module + '.py')
        if path.is_symlink():
            raise ValueError('symlink not accepted')
        data = path.read_bytes()
        result.update(blob=blob_id(data), sha256=sha256(data).hexdigest())
        tree = ast.parse(data)
        imports = {}
        declared = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                imports.setdefault(node.module, set()).update(a.name for a in node.names)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                declared.add(node.name)
            elif isinstance(node, ast.Assign):
                declared.update(name for x in node.targets for name in assignment_names(x))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                declared.add(node.target.id)
        result.update(imports={k: sorted(v) for k, v in imports.items()}, declared=sorted(declared))
    except (OSError, ValueError, SyntaxError) as exc:
        result['error'] = type(exc).__name__
    result['captured_at_ns'] = time_ns()
    return result



def _verify_source(pre, post, pred, pins):
    origin, target = pred['origin'], pred['target']
    complete = ('error' not in pre and 'error' not in post and target in pins and
                pre.get('module') == origin and post.get('module') == target and
                pre.get('blob') == pins[origin] and post.get('blob') == pins[target] and
                pred['raw_pre'] == pre and pred['symbols'] == pre.get('imports', {}).get(target, [])
                and bool(pred['symbols']) and pred['expected_target_blob'] == pins[target])
    missing = sorted(set(pred['symbols']) - set(post.get('declared', [])))
    status = 'FAILED' if complete and missing else 'VERIFIED_SOURCE' if complete else 'AMBIGUOUS'
    return {'research_outcome': status, 'missing_symbols': missing,
            'contradictions': [{'missing_symbols': missing}] if status == 'FAILED' else [],
            'research_raw_post': post}


def _recover_reports(kernel, ledger, scope, pins, guard=None, validate_authority=None):
    """Recover committed results without repeating source reads; single writer only."""
    prior = ledger.recover() if ledger.path.exists() else []
    known = {}
    for report in prior:
        if report.get('research_scope') == scope:
            if report['cycle_id'] in known:
                raise ValueError('duplicate research cycle in knowledge ledger')
            known[report['cycle_id']] = report
    rows = kernel.prediction_ledger.db.execute(
        'SELECT p.cycle_id,p.payload_json,p.payload_sha256,p.frozen_at,r.payload_json,r.recorded_at '
        'FROM frozen_predictions p LEFT JOIN results r ON p.prediction_id=r.prediction_id '
        'ORDER BY p.rowid,r.rowid').fetchall()
    seen = set()
    recovered = []
    for cycle, payload, digest, frozen_at, result_json, recorded_at in rows:
        pred = json.loads(payload)
        if pred.get('research_scope') != scope:
            continue
        if cycle in seen or _hash(pred) != digest:
            raise ValueError('duplicate or inconsistent frozen research prediction')
        seen.add(cycle)
        origin, target = pred['origin'], pred['target']
        if origin not in pins or (target is not None and target not in pins):
            raise ValueError('research scope mismatch')
        if guard:
            guard('verify', {'prediction_sha256': digest})
        result = json.loads(result_json) if result_json is not None else {}
        verification = result.get('verification', {})
        post = verification.get('research_raw_post')
        outcome = 'AMBIGUOUS'
        if result.get('status') == CycleStatus.COMPLETED.value and isinstance(post, dict):
            recomputed = _verify_source(pred['raw_pre'], post, pred, pins)
            if recomputed != {k:v for k,v in verification.items() if k != "verification_authority_hash"} or result.get('contradictions') != recomputed['contradictions']:
                raise ValueError('inconsistent research verification')
            if not (pred['raw_pre']['captured_at_ns'] <= int(frozen_at * 1e9) <= post['observed_at_ns'] <= int(recorded_at * 1e9)):
                raise ValueError('inconsistent research timestamps')
            outcome = recomputed['research_outcome']
        elif result.get('status') == CycleStatus.FAILED.value:
            outcome = 'FAILED'
        if validate_authority:
            validate_authority(pred, post, outcome, verification, frozen_at, recorded_at)
        knowledge = [{'origin': origin, 'target': target, 'symbol': symbol,
                      'source_blob': pins[origin], 'target_blob': pins[target]}
                     for symbol in pred['symbols']] if outcome == 'VERIFIED_SOURCE' else []
        question = (f'Which pinned dependencies of {target} can be verified next, and which imports are exercised at runtime?'
                    if knowledge else f'What additional observation is needed to resolve {origin} -> {target}?')
        report = {'research_scope': scope, 'cycle_id': cycle, 'origin': origin, 'target': target,
                  'raw_pre': pred['raw_pre'], 'prediction': pred, 'prediction_sha256': digest,
                  'raw_post': post, 'diff': {'missing': verification['missing_symbols']} if post is not None else None,
                  'outcome': outcome, 'verification': verification, 'error': result.get('error'),
                  'recovery_status': 'COMMITTED_RESULT' if result_json is not None else 'INTERRUPTED_NO_RESULT',
                  'frozen_at': frozen_at, 'result_recorded_at': recorded_at,
                  'knowledge': knowledge, 'next_question': question,
                  'rsi_updated': False, 'external_action_allowed': False}
        if cycle in known:
            if known[cycle] != report:
                raise ValueError('knowledge record conflicts with heartbeat evidence')
        else:
            ledger.record(report)
        recovered.append(report)
    if set(known) - seen:
        raise ValueError('knowledge record has no matching heartbeat prediction')
    return recovered

def run_research(brain, kernel, root: Path, seed: str, pins: dict[str, str], ledger_path: Path,
                 *, max_steps: int = 8, guard=None, reader=None, validate_authority=None) -> dict:
    """Resume a finite, pinned research graph; retain unsuccessful cycles too."""
    if type(max_steps) is not int or not 1 <= max_steps <= 64:
        raise ValueError('bounded step count required')
    if seed not in pins or any(type(k) is not str or not k.isidentifier() or
                               type(v) is not str or len(v) != 40 or
                               any(c not in '0123456789abcdef' for c in v)
                               for k, v in pins.items()):
        raise ValueError('explicit local source pins required')
    root = Path(root).resolve()
    ledger_path = Path(ledger_path)
    ledger = KnowledgeLedger(ledger_path)
    scope = sha256(canonical({'version': 3 if validate_authority else 2, 'seed': seed, 'pins': pins}).encode()).hexdigest()
    action = 'offline_source_research:' + scope
    read = reader or _read
    reports = _recover_reports(kernel, ledger, scope, pins, guard, validate_authority)
    # Rehydrate the dedicated research effect history, not service counters or RSI.
    if not hasattr(brain, '_research_seen'):
        brain._research_seen = set()

    def learn_report(report):
        key = (scope, report['cycle_id'])
        if report['outcome'] == 'VERIFIED_SOURCE' and key not in brain._research_seen:
            if guard:
                guard('learn', {'prediction_sha256': report['prediction_sha256']})
            brain.engine.learn_action_effect(action=action, observed_outcome='verified_import_relationship', verified=True)
            brain._research_seen.add(key)

    for report in reports:
        learn_report(report)
    attempted = {(r['origin'], r['target']) for r in reports}
    reachable = {seed}
    # Only verified relationships expand the research frontier.
    while True:
        expanded = reachable | {r['target'] for r in reports if r['origin'] in reachable and r['outcome'] == 'VERIFIED_SOURCE'}
        if expanded == reachable:
            break
        reachable = expanded
    new = []
    timings = []
    for _ in range(max_steps):
        selected = None
        for origin in sorted(reachable, key=lambda n: (n != seed, n)):
            current = read(root, origin)
            if current.get('blob') != pins[origin] or 'error' in current:
                if (origin, None) not in attempted:
                    selected = (origin, None)
                    break
                continue
            for target in sorted(current['imports']):
                if target in pins and target != origin and (origin, target) not in attempted:
                    selected = (origin, target)
                    break
            if selected:
                break
        if selected is None:
            break
        origin, target = selected
        plan_ref = None
        def plan(pre, pred, proposal):
            nonlocal plan_ref
            plan_ref = guard("plan", pred) if guard else None
            return {"scope": "offline_pinned_source_read", "audit": plan_ref}
        def observe():
            return read(root, origin)
        def predict(pre):
            if guard:
                guard('reason', pre)
            prior_effect, prior_confidence = brain.engine.predict(action)
            return {'research_scope': scope, 'origin': origin, 'raw_pre': pre, 'target': target, 'expected_target_blob': pins.get(target),
                    'symbols': pre.get('imports', {}).get(target, []),
                    'brain_prior_outcome': prior_effect, 'brain_prior_frequency': prior_confidence}
        def propose(pre, pred):
            return {'kind': 'read_pinned_local_source', 'target': pred['target']}
        def classify(proposal):
            return proposal != {'kind': 'read_pinned_local_source', 'target': target} or (target is not None and target not in pins)
        def execute(proposal):
            if classify(proposal):
                raise PermissionError('only pinned local source reads allowed')
            post = read(root, target) if target is not None else {'observed_at_ns': time_ns(), 'error': 'MissingPinnedOrigin'}
            if guard:
                post['planning_authority_hash'] = plan_ref
            return post
        def difference(pre, post):
            return {'missing': sorted(set(pre.get('imports', {}).get(target, [])) - set(post.get('declared', [])))}
        def verify(pre, post, pred):
            ref = guard('verify', {'prediction': pred, 'post': post}) if guard else None
            result = _verify_source(pre, post, pred, pins)
            if guard:
                result['verification_authority_hash'] = ref
            return result
        def learn(state):
            recovered = _recover_reports(kernel, ledger, scope, pins, guard, validate_authority)
            report = next(r for r in recovered if r['cycle_id'] == state.cycle_id)
            learn_report(report)
            new.append(report)
        state = kernel.run_cycle(observe=observe, predict=predict, propose=propose,
                                 plan=plan,
                                 is_protected=classify, execute_internal=execute, verify=verify,
                                 diff=difference, learn=learn, provenance={'scope': 'offline_source_research', 'research_scope': scope})
        timings.append({'cycle_id': state.cycle_id, 'latency_ns': dict(state.latency_ns)})
        attempted.add(selected)
        reports.append(new[-1])
        if new[-1]['outcome'] == 'VERIFIED_SOURCE':
            reachable.add(target)
    return {'research_scope': scope, 'new_reports': new, 'history_count': len(reports),
            'knowledge': [edge for r in reports for edge in r['knowledge']],
            'next_question': reports[-1]['next_question'] if reports else 'Which pinned local dependency should be observed?',
            'timings': timings, 'brain_prediction': brain.engine.predict(action), 'rsi_updated': False}
