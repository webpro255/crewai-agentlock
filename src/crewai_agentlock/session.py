"""``agentlock_session`` context manager that publishes an ``AuthContext``.

Wrap a ``Crew.kickoff()`` call in this context manager to make every locked
tool call inside it see the supplied identity. Sessions nest correctly via
``contextvars.Token`` and isolate per asyncio task / thread the same way the
underlying context variable does.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from crewai_agentlock._context import (
    AuthContext,
    reset_active_context,
    set_active_context,
)


@contextmanager
def agentlock_session(
    *,
    user_id: str = "",
    role: str = "",
    session_id: str = "",
    metadata: dict[str, Any] | None = None,
) -> Iterator[AuthContext]:
    """Set the active ``AuthContext`` for the duration of the ``with`` block.

    Locked tools call ``resolve_context`` from inside ``_run`` / ``_arun``
    and read whatever this manager publishes. Nesting is supported: inner
    sessions shadow outer ones, and exiting restores the previous state.

    Yields the resolved ``AuthContext`` so callers can introspect or mutate
    its ``metadata`` while the session is open.
    """
    ctx = AuthContext(
        user_id=user_id,
        role=role,
        session_id=session_id,
        metadata=dict(metadata) if metadata else {},
    )
    token = set_active_context(ctx)
    try:
        yield ctx
    finally:
        reset_active_context(token)
