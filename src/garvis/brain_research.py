"""Bounded source-only research through the existing Brain and heartbeat.
Adrien D. Thomas / ProCityHub. No external execution or live RSI updates.
"""
from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path
from time import time_ns

from .heartbeat_kernel import CycleStatus
from .knowledge_map import blob_id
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
                declared.update(x.id for x in node.targets if isinstance(x, ast.Name))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                declared.add(node.target.id)
        result.update(imports={k: sorted(v) for k, v in imports.items()}, declared=sorted(declared))
    except (OSError, ValueError, SyntaxError) as exc:
        result['error'] = type(exc).__name__
    result['captured_at_ns'] = time_ns()
    return result


def run_research(brain, kernel, root: Path, seed: str, pins: dict[str, str], ledger_path: Path,
                 *, max_steps: int = 8) -> dict:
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
    scope = sha256(canonical({'seed': seed, 'pins': pins}).encode()).hexdigest()
    action = 'offline_source_research:' + scope
    prior = ledger.recover() if ledger_path.exists() else []
    reports = [r for r in prior if r.get('research_scope') == scope]
    # Rehydrate the dedicated research effect history, not service counters or RSI.
    if not hasattr(brain, '_research_seen'):
        brain._research_seen = set()

    def learn_report(report):
        key = (scope, report['cycle_id'])
        if report['outcome'] == 'VERIFIED_SOURCE' and key not in brain._research_seen:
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
            current = _read(root, origin)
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
        def observe():
            return _read(root, origin)
        def predict(pre):
            prior_effect, prior_confidence = brain.engine.predict(action)
            return {'raw_pre': pre, 'target': target, 'expected_target_blob': pins.get(target),
                    'symbols': pre.get('imports', {}).get(target, []),
                    'brain_prior_outcome': prior_effect, 'brain_prior_frequency': prior_confidence}
        def propose(pre, pred):
            return {'kind': 'read_pinned_local_source', 'target': pred['target']}
        def classify(proposal):
            return proposal != {'kind': 'read_pinned_local_source', 'target': target} or (target is not None and target not in pins)
        def execute(proposal):
            if classify(proposal):
                raise PermissionError('only pinned local source reads allowed')
            return _read(root, target) if target is not None else {'observed_at_ns': time_ns(), 'error': 'MissingPinnedOrigin'}
        def difference(pre, post):
            return {'missing': sorted(set(pre.get('imports', {}).get(target, [])) - set(post.get('declared', [])))}
        def verify(pre, post, pred):
            complete = ('error' not in pre and 'error' not in post and target is not None and
                        pre.get('blob') == pins[origin] and post.get('blob') == pins[target] and
                        pred['raw_pre'] == pre and bool(pred['symbols']))
            missing = sorted(set(pred['symbols']) - set(post.get('declared', [])))
            status = ('FAILED' if complete and missing else 'VERIFIED_SOURCE' if complete else 'AMBIGUOUS')
            return {'research_outcome': status, 'missing_symbols': missing,
                    'contradictions': [{'missing_symbols': missing}] if status == 'FAILED' else []}
        def learn(state):
            outcome = state.verification.get('research_outcome', 'FAILED' if state.status is CycleStatus.FAILED else 'AMBIGUOUS')
            knowledge = [{'origin': origin, 'target': target, 'symbol': symbol,
                          'source_blob': pins[origin], 'target_blob': pins[target]}
                         for symbol in state.prediction['symbols']] if outcome == 'VERIFIED_SOURCE' else []
            question = (f'Which pinned dependencies of {target} can be verified next, and which imports are exercised at runtime?'
                        if knowledge else f'What additional observation is needed to resolve {origin} -> {target}?')
            report = {'research_scope': scope, 'cycle_id': state.cycle_id, 'origin': origin, 'target': target,
                      'raw_pre': state.raw_pre, 'prediction': dict(state.prediction), 'prediction_sha256': state.prediction_sha256,
                      'raw_post': state.raw_post, 'diff': state.diff, 'outcome': outcome,
                      'verification': dict(state.verification), 'error': state.error, 'knowledge': knowledge,
                      'next_question': question, 'rsi_updated': False, 'external_action_allowed': False}
            ledger.record(report)
            learn_report(report)
            new.append(report)
        state = kernel.run_cycle(observe=observe, predict=predict, propose=propose,
                                 plan=lambda pre, pred, proposal: {'scope': 'offline_pinned_source_read'},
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
