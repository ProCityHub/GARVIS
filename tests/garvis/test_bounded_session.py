"""Tests for the bounded conversation session (context-window guard)."""

import pytest

from garvis.bounded_session import BoundedSession


class FakeInner:
    def __init__(self, items=None):
        self.items = list(items or [])
        self.cleared = False

    async def get_items(self, limit=None):
        return list(self.items) if limit is None else list(self.items[-limit:])

    async def add_items(self, items):
        self.items.extend(items)

    async def pop_item(self):
        return self.items.pop() if self.items else None

    async def clear_session(self):
        self.items = []
        self.cleared = True


def msg(i, size=10):
    return {"role": "user", "content": f"m{i}:" + "x" * size}


@pytest.mark.asyncio
async def test_reads_bounded_to_most_recent_items():
    inner = FakeInner([msg(i) for i in range(500)])
    s = BoundedSession(inner, max_items=40, max_chars=1_000_000)
    out = await s.get_items()
    assert len(out) == 40
    assert out[0]["content"].startswith("m460:")
    assert out[-1]["content"].startswith("m499:")


@pytest.mark.asyncio
async def test_character_budget_drops_oldest_first():
    inner = FakeInner([
        {"c": "a" * 90_000},
        {"c": "b" * 90_000},
        {"c": "tail"},
    ])
    s = BoundedSession(inner, max_items=40, max_chars=120_000)
    out = await s.get_items()
    assert out[-1]["c"] == "tail"
    assert len(out) == 2


@pytest.mark.asyncio
async def test_single_oversized_newest_item_still_returned():
    inner = FakeInner([{"c": "giant" * 100_000}])
    s = BoundedSession(inner, max_items=40, max_chars=1_000)
    assert len(await s.get_items()) == 1


@pytest.mark.asyncio
async def test_caller_limit_respected_and_clamped():
    inner = FakeInner([msg(i) for i in range(100)])
    s = BoundedSession(inner, max_items=40, max_chars=1_000_000)
    assert len(await s.get_items(limit=5)) == 5
    assert len(await s.get_items(limit=999)) == 40


@pytest.mark.asyncio
async def test_writes_delegate_and_nothing_deleted_on_read():
    inner = FakeInner([msg(i) for i in range(100)])
    s = BoundedSession(inner, max_items=10, max_chars=1_000_000)
    await s.get_items()
    assert len(inner.items) == 100
    await s.add_items([msg(100)])
    assert len(inner.items) == 101
    await s.clear_session()
    assert inner.cleared is True


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("GARVIS_MAX_HISTORY_ITEMS", "7")
    monkeypatch.setenv("GARVIS_MAX_HISTORY_CHARS", "5000")
    s = BoundedSession(FakeInner())
    assert s.max_items == 7 and s.max_chars == 5000


def test_rejects_bad_construction():
    with pytest.raises(ValueError):
        BoundedSession(None)
    with pytest.raises(ValueError):
        BoundedSession(FakeInner(), max_items=-1)


@pytest.mark.asyncio
async def test_default_factory_returns_bounded(tmp_path, monkeypatch):
    monkeypatch.delenv("GARVIS_MAX_HISTORY_ITEMS", raising=False)
    monkeypatch.delenv("GARVIS_MAX_HISTORY_CHARS", raising=False)
    from garvis.assistant import _default_session_factory
    s = _default_session_factory("test", tmp_path / "s.db")
    assert isinstance(s, BoundedSession)


def test_zero_bounds_rejected_not_silently_defaulted():
    # CAND03: 0 previously fell through `0 or default` to env/default.
    with pytest.raises(ValueError):
        BoundedSession(FakeInner(), max_items=0)
    with pytest.raises(ValueError):
        BoundedSession(FakeInner(), max_chars=0)
    with pytest.raises(ValueError):
        BoundedSession(FakeInner(), max_chars=-5)


def test_non_integer_bounds_rejected():
    for bad in (True, 1.5, "10"):
        with pytest.raises(ValueError):
            BoundedSession(FakeInner(), max_items=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BoundedSession(FakeInner(), max_chars=bad)  # type: ignore[arg-type]


def test_explicit_positive_bounds_kept_and_none_uses_default(monkeypatch):
    monkeypatch.delenv("GARVIS_MAX_HISTORY_ITEMS", raising=False)
    monkeypatch.delenv("GARVIS_MAX_HISTORY_CHARS", raising=False)
    s = BoundedSession(FakeInner(), max_items=1, max_chars=1)
    assert s.max_items == 1 and s.max_chars == 1
    d = BoundedSession(FakeInner())
    assert d.max_items == 40 and d.max_chars == 120_000
@pytest.mark.asyncio
async def test_sqlite_cold_start_recovers_bounded_window_full_history_intact(tmp_path):
    """CAND02: write via BoundedSession(NativeSQLiteSession), drop every
    object (simulated process restart), reopen the same SQLite file cold,
    and verify the bounded window is recovered while full history remains
    on disk untouched."""
    from garvis.native_session import NativeSQLiteSession

    db = tmp_path / "session.db"
    inner = NativeSQLiteSession("cold", db)
    s = BoundedSession(inner, max_items=10, max_chars=1_000_000)
    await s.add_items([msg(i) for i in range(100)])
    assert len(await s.get_items()) == 10
    inner.close()
    del s, inner  # cold start: no in-memory state survives

    inner2 = NativeSQLiteSession("cold", db)
    try:
        s2 = BoundedSession(inner2, max_items=10, max_chars=1_000_000)
        out = await s2.get_items()
        assert len(out) == 10
        assert out[0]["content"].startswith("m90:")
        assert out[-1]["content"].startswith("m99:")
        # Full history still on disk: bounded reads deleted nothing.
        full = await inner2.get_items()
        assert len(full) == 100
        assert full[0]["content"].startswith("m0:")
        # A different session id on the same file sees nothing (isolation).
        other = NativeSQLiteSession("other", db)
        try:
            assert await other.get_items() == []
        finally:
            other.close()
    finally:
        inner2.close()
