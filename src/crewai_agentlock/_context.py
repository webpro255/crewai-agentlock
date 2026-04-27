"""Authorization context resolution for CrewAI tool calls.

CrewAI strips unknown kwargs during ``args_schema`` validation in both
``BaseTool._validate_kwargs`` and ``CrewStructuredTool._parse_args``, so the
LangChain reserved-kwargs trick does not survive into ``_run``. Identity
flows through a context variable instead, set by ``agentlock_session()``,
with wrapper defaults and an optional resolver as fallbacks.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class AuthContext:
    """Caller identity passed to ``gate.authorize``.

    Mirrors the shape of ``langchain_agentlock._context.AuthContext`` and
    ``openai_agentlock.identity.Identity`` so users moving between framework
    integrations see the same fields.
    """

    user_id: str = ""
    role: str = ""
    session_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# Public alias for parity with openai-agentlock naming.
Identity = AuthContext


_ACTIVE_CONTEXT: contextvars.ContextVar[AuthContext | None] = contextvars.ContextVar(
    "crewai_agentlock_active_context",
    default=None,
)


def get_active_context() -> AuthContext | None:
    """Return the ``AuthContext`` set by the innermost ``agentlock_session``."""
    return _ACTIVE_CONTEXT.get()


def set_active_context(ctx: AuthContext | None) -> contextvars.Token[AuthContext | None]:
    """Set the active context. Returns a reset token for the caller to use."""
    return _ACTIVE_CONTEXT.set(ctx)


def reset_active_context(token: contextvars.Token[AuthContext | None]) -> None:
    _ACTIVE_CONTEXT.reset(token)


@runtime_checkable
class IdentityResolver(Protocol):
    """Callable that derives an ``AuthContext`` for a single tool call.

    Receives the wrapped tool and the tool kwargs (post args_schema validation)
    and returns the identity to use. Resolvers run at the highest precedence,
    above the active context var and wrapper defaults.
    """

    def __call__(self, tool: Any, kwargs: dict[str, Any]) -> AuthContext: ...


ContextExtractor = Callable[[Any, dict[str, Any]], AuthContext]


def merge(primary: AuthContext, fallback: AuthContext) -> AuthContext:
    """Return a new AuthContext where ``primary`` overrides ``fallback`` per field."""
    return AuthContext(
        user_id=primary.user_id or fallback.user_id,
        role=primary.role or fallback.role,
        session_id=primary.session_id or fallback.session_id,
        metadata={**fallback.metadata, **primary.metadata},
    )


def resolve_context(
    tool: Any,
    kwargs: dict[str, Any],
    *,
    resolver: IdentityResolver | None = None,
    defaults: AuthContext | None = None,
) -> AuthContext:
    """Resolve the caller identity for one tool invocation.

    Precedence (highest first):
      1. ``resolver(tool, kwargs)`` if supplied.
      2. The ``AuthContext`` set by the innermost ``agentlock_session()``.
      3. ``defaults`` configured on the wrapper.
      4. Empty ``AuthContext`` (the gate denies anything that requires auth).
    """
    base = defaults or AuthContext()
    active = _ACTIVE_CONTEXT.get()
    resolved = merge(active, base) if active is not None else base
    if resolver is not None:
        override = resolver(tool, kwargs)
        resolved = merge(override, resolved)
    return resolved
