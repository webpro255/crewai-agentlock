"""Tests for ``crewai_agentlock.wrapper``."""

from __future__ import annotations

from typing import Any

import pytest
from agentlock import AgentLockPermissions, AuthorizationGate, RateLimitConfig
from agentlock.exceptions import DeniedError
from crewai.tools import BaseTool, tool

from crewai_agentlock._context import AuthContext
from crewai_agentlock.session import agentlock_session
from crewai_agentlock.wrapper import is_wrapped, wrap_tool


def _greet_tool() -> BaseTool:
    @tool
    def greet(name: str) -> str:
        """Greet someone by name."""
        return f"hi {name}"

    return greet


def _counter_tool() -> tuple[BaseTool, list[int]]:
    counts: list[int] = []

    @tool
    def counter(value: str) -> str:
        """Count and echo a value."""
        counts.append(1)
        return f"n={len(counts)}:{value}"

    return counter, counts


def test_wrap_tool_returns_basetool_instance(gate, allow_perms):
    wrapped = wrap_tool(_greet_tool(), gate, allow_perms, default_role="analyst")
    assert isinstance(wrapped, BaseTool)
    assert is_wrapped(wrapped)


def test_wrap_tool_preserves_tool_metadata(gate, allow_perms):
    inner = _greet_tool()
    wrapped = wrap_tool(inner, gate, allow_perms, default_role="analyst")
    assert wrapped.name == inner.name
    assert wrapped.args_schema is inner.args_schema
    # Description is augmented by BaseTool but the original docstring survives
    assert "Greet someone by name." in wrapped.description


def test_allow_path_runs_inner_tool(gate, allow_perms):
    wrapped = wrap_tool(_greet_tool(), gate, allow_perms, default_role="analyst")
    assert wrapped.run(name="Alice") == "hi Alice"


def test_deny_returns_formatter_string_by_default(gate, deny_perms):
    wrapped = wrap_tool(_greet_tool(), gate, deny_perms, default_role="analyst")
    out = wrapped.run(name="Alice")
    assert "denied" in out
    assert "audit_id=" in out


def test_deny_does_not_invoke_inner(gate, deny_perms):
    counter, counts = _counter_tool()
    wrapped = wrap_tool(counter, gate, deny_perms, default_role="analyst")
    wrapped.run(value="x")
    assert counts == []


def test_raise_on_deny_raises_deniederror(gate, deny_perms):
    wrapped = wrap_tool(
        _greet_tool(),
        gate,
        deny_perms,
        default_role="analyst",
        raise_on_deny=True,
    )
    with pytest.raises(DeniedError):
        wrapped.run(name="Alice")


def test_rate_limit_denies_second_call(gate):
    perms = AgentLockPermissions(
        risk_level="low",
        requires_auth=False,
        allowed_roles=["analyst"],
        rate_limit=RateLimitConfig(max_calls=1, window_seconds=60),
    )
    counter, counts = _counter_tool()
    wrapped = wrap_tool(counter, gate, perms, default_role="analyst", default_user_id="u")
    first = wrapped.run(value="a")
    second = wrapped.run(value="b")
    assert first == "n=1:a"
    assert "denied" in second
    assert "rate_limited" in second
    assert len(counts) == 1


def test_active_session_overrides_defaults(gate, deny_perms):
    wrapped = wrap_tool(_greet_tool(), gate, deny_perms, default_role="analyst")
    with agentlock_session(user_id="alice", role="admin"):
        result = wrapped.run(name="Alice")
    assert result == "hi Alice"


def test_resolver_overrides_session(gate, deny_perms):
    def resolver(_inner: Any, _kwargs: dict[str, Any]) -> AuthContext:
        return AuthContext(user_id="root", role="admin")

    wrapped = wrap_tool(
        _greet_tool(),
        gate,
        deny_perms,
        identity_resolver=resolver,
        default_role="analyst",
    )
    with agentlock_session(user_id="alice", role="reader"):
        out = wrapped.run(name="Alice")
    assert out == "hi Alice"


def test_structured_tool_path_runs_authorization(gate, deny_perms):
    """Confirm CrewAI's actual call path (to_structured_tool().invoke()) is gated."""
    wrapped = wrap_tool(_greet_tool(), gate, deny_perms, default_role="analyst")
    structured = wrapped.to_structured_tool()
    out = structured.invoke({"name": "Alice"})
    assert "denied" in out
    with agentlock_session(user_id="u", role="admin"):
        assert structured.invoke({"name": "Alice"}) == "hi Alice"


def test_unregistered_tool_is_auto_registered(allow_perms):
    fresh_gate = AuthorizationGate()
    wrapped = wrap_tool(_greet_tool(), fresh_gate, allow_perms, default_role="analyst")
    assert "greet" in fresh_gate.registered_tools
    assert wrapped.run(name="ok") == "hi ok"


def test_provenance_recorded_when_session_id_present(gate, allow_perms):
    wrapped = wrap_tool(_greet_tool(), gate, allow_perms, default_role="analyst")
    with agentlock_session(user_id="u", role="analyst", session_id="sess-xyz"):
        wrapped.run(name="Q")
    state = gate._context_tracker.get("sess-xyz")
    assert state is not None
    assert len(state.provenance_log) >= 1
    assert state.provenance_log[-1].tool_name == "greet"


async def test_arun_routes_through_authorization(gate, deny_perms):
    wrapped = wrap_tool(_greet_tool(), gate, deny_perms, default_role="analyst")
    out = await wrapped.arun(name="Alice")
    assert "denied" in out
    with agentlock_session(user_id="u", role="admin"):
        assert await wrapped.arun(name="Alice") == "hi Alice"


def test_wrong_input_type_raises(gate, allow_perms):
    with pytest.raises(TypeError):
        wrap_tool("not-a-tool", gate, allow_perms)  # type: ignore[arg-type]


def test_dict_permissions_accepted(gate):
    wrapped = wrap_tool(
        _greet_tool(),
        gate,
        {
            "risk_level": "low",
            "requires_auth": False,
            "allowed_roles": ["analyst"],
        },
        default_role="analyst",
    )
    assert wrapped.run(name="ok") == "hi ok"
