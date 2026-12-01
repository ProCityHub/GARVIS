from garvis.genesis_context import ContextMemory


def test_context_recall_and_correction():
    memory = ContextMemory()
    assert memory.predict("a") is None
    memory.learn("a", 3, verified=True)
    memory.learn("b", 5, verified=True)
    assert memory.predict("a") == 3
    memory.learn("a", 9, verified=False)
    assert memory.predict("a") == 3
    memory.learn("a", 7, verified=True)
    restored = ContextMemory.restore(memory.checkpoint())
    assert restored.predict("a") == 7
    assert restored.predict("b") == 5
