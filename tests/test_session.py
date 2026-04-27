"""Tests for ``crewai_agentlock.session``."""

from __future__ import annotations

import asyncio
import threading

from crewai_agentlock._context import get_active_context
from crewai_agentlock.session import agentlock_session


def test_session_publishes_identity():
    assert get_active_context() is None
    with agentlock_session(user_id="alice", role="admin", session_id="s-1"):
        active = get_active_context()
        assert active is not None
        assert active.user_id == "alice"
        assert active.role == "admin"
        assert active.session_id == "s-1"
    assert get_active_context() is None


def test_session_nesting_restores_outer():
    with agentlock_session(user_id="outer", role="reader"):
        with agentlock_session(user_id="inner", role="admin"):
            inner = get_active_context()
            assert inner is not None
            assert inner.user_id == "inner"
            assert inner.role == "admin"
        outer = get_active_context()
        assert outer is not None
        assert outer.user_id == "outer"
        assert outer.role == "reader"
    assert get_active_context() is None


def test_session_metadata_dict_is_independent_copy():
    payload = {"trace_id": "abc"}
    with agentlock_session(metadata=payload) as ctx:
        ctx.metadata["new"] = 1
    assert "new" not in payload


def test_session_isolated_per_thread():
    seen: dict[str, str | None] = {}

    def child() -> None:
        ctx = get_active_context()
        seen["child_user"] = ctx.user_id if ctx is not None else None

    with agentlock_session(user_id="parent", role="admin"):
        t = threading.Thread(target=child)
        t.start()
        t.join()
    # New thread does not inherit parent's contextvar value automatically
    # (contextvars only auto-copy across asyncio tasks, not threads).
    assert seen["child_user"] is None


def test_session_propagates_to_asyncio_tasks():
    captured: list[str] = []

    async def child() -> None:
        ctx = get_active_context()
        captured.append(ctx.user_id if ctx is not None else "")

    async def main() -> None:
        with agentlock_session(user_id="alice", role="admin"):
            # asyncio.create_task copies the current context by default
            await asyncio.create_task(child())

    asyncio.run(main())
    assert captured == ["alice"]
