"""Tests for ``@authorized_tool``."""

from __future__ import annotations

import pytest
from agentlock import AgentLockPermissions
from agentlock.exceptions import DeniedError
from crewai.tools import BaseTool

from crewai_agentlock.decorator import authorized_tool
from crewai_agentlock.session import agentlock_session


def test_bare_usage_uses_function_name(gate):
    @authorized_tool(
        gate=gate,
        risk_level="low",
        requires_auth=False,
        allowed_roles=["analyst"],
        default_role="analyst",
    )
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    assert isinstance(add, BaseTool)
    assert add.name == "add"
    assert add.run(a=2, b=3) == 5


def test_explicit_name(gate):
    @authorized_tool(
        "summer",
        gate=gate,
        risk_level="low",
        requires_auth=False,
        allowed_roles=["analyst"],
        default_role="analyst",
    )
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    assert add.name == "summer"


def test_denial_returns_string_by_default(gate):
    @authorized_tool(
        gate=gate,
        risk_level="high",
        requires_auth=True,
        allowed_roles=["admin"],
        default_role="analyst",
    )
    def privileged(x: int) -> int:
        """Privileged op."""
        return x

    out = privileged.run(x=1)
    assert isinstance(out, str)
    assert "denied" in out


def test_raise_on_deny_raises(gate):
    @authorized_tool(
        gate=gate,
        risk_level="high",
        requires_auth=True,
        allowed_roles=["admin"],
        default_role="analyst",
        raise_on_deny=True,
    )
    def privileged(x: int) -> int:
        """Privileged op."""
        return x

    with pytest.raises(DeniedError):
        privileged.run(x=1)


def test_permissions_object_passthrough(gate):
    perms = AgentLockPermissions(
        risk_level="low", requires_auth=False, allowed_roles=["analyst"]
    )

    @authorized_tool(gate=gate, permissions=perms, default_role="analyst")
    def echo(s: str) -> str:
        """Echo."""
        return s

    assert echo.run(s="hi") == "hi"


def test_decorator_respects_active_session(gate):
    @authorized_tool(
        gate=gate,
        risk_level="high",
        requires_auth=True,
        allowed_roles=["admin"],
        default_role="analyst",
    )
    def privileged(x: int) -> int:
        """Privileged op."""
        return x * 2

    with agentlock_session(user_id="u", role="admin"):
        assert privileged.run(x=5) == 10
