"""Genesis X sustained synthetic recall and correction; Adrien D. Thomas.

This tests contextual prediction, not consciousness or physical Lattice Law.
"""
import json

from garvis.genesis_context import ContextMemory


def test_sustained_context_propagation():
    memory = ContextMemory()
    contexts = ("main", "other", "unknown")
    hits = eligible = 0
    for cycle in range(1200):
        key = contexts[cycle % len(contexts)]
        # Freeze prediction before retrieving the independent synthetic fixture.
        prediction = memory.predict(key)
        before = memory.checkpoint()
        observed = (cycle % 3 + cycle // 300) % 2
        verified = cycle % 17 != 0
        if verified and prediction is not None:
            eligible += 1
            hits += int(prediction == observed)
        memory.learn(key, observed, verified=verified)
        if not verified:
            assert memory.checkpoint() == before
        else:
            assert memory.predict(key) == observed
        if cycle % 100 == 99:
            checkpoint = json.loads(json.dumps(memory.checkpoint()))
            memory = ContextMemory.restore(checkpoint)
            assert memory.checkpoint() == checkpoint
    assert eligible > 1000
    assert hits / eligible > 0.95
    assert set(memory.checkpoint()) == set(contexts)


def test_prediction_error_is_not_evidence_rejection():
    memory = ContextMemory()
    memory.learn("main", 0, verified=True)
    frozen = memory.predict("main")
    memory.learn("main", 1, verified=True)
    assert frozen == 0
    assert memory.predict("main") == 1
