"""Genesis X Alpha/Omega transfer benchmark; Adrien D. Thomas.

Synthetic prediction problem, not evidence of AGI or physical Lattice Law.
"""
import json

from garvis.genesis_context import ContextMemory


def test_alpha_omega_transfer(tmp_path):
    # Hidden fixture: three contexts, then an abrupt reversal.
    contexts = ("main", "other", "unknown")
    labels = {"main": 1, "other": 0, "unknown": 1}
    trained = ContextMemory()
    for key in contexts:
        trained.predict(key)
        trained.learn(key, labels[key], verified=True)

    # Omega: serialize. Alpha: restore into a new instance.
    checkpoint = tmp_path / "omega.json"
    checkpoint.write_text(json.dumps(trained.checkpoint()), encoding="utf-8")
    retained = ContextMemory.restore(json.loads(checkpoint.read_text(encoding="utf-8")))
    fresh = ContextMemory()
    hits = {"retained": 0, "fresh": 0}
    records = []
    for cycle in range(120):
        key = contexts[cycle % 3]
        verified = cycle % 7 != 0
        learners = {"retained": retained, "fresh": fresh}
        predictions = {name: memory.predict(key) for name, memory in learners.items()}
        before = {name: memory.checkpoint() for name, memory in learners.items()}
        # Freeze both predictions before reading the fixture.
        observed = labels[key] if cycle < 60 else 1 - labels[key]
        for name, memory in learners.items():
            if verified:
                hits[name] += int(predictions[name] == observed)
            memory.learn(key, observed, verified=verified)
            if not verified:
                assert memory.checkpoint() == before[name]
        records.append({
            "cycle": cycle, "context": key, "predictions": predictions,
            "observed": observed, "verified": verified,
        })

    eligible = sum(record["verified"] is True for record in records)
    # Abstentions count as misses, not excluded observations.
    assert hits["retained"] > hits["fresh"]
    assert retained.checkpoint() == {key: 1 - labels[key] for key in contexts}
    assert eligible == 102
    assert hits["retained"] == 99
    assert hits["fresh"] == 96
    print(json.dumps({"eligible": eligible, "hits": hits, "records": records}))
