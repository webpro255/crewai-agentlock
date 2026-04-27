"""Shared pytest fixtures for crewai-agentlock tests."""

from __future__ import annotations

from typing import Any

import pytest
from agentlock import AgentLockPermissions, AuthorizationGate
from agentlock.audit import InMemoryAuditBackend
from crewai.tools import BaseTool, tool


@pytest.fixture
def audit_backend() -> InMemoryAuditBackend:
    return InMemoryAuditBackend()


@pytest.fixture
def gate(audit_backend: InMemoryAuditBackend) -> AuthorizationGate:
    return AuthorizationGate(audit_backend=audit_backend)


@pytest.fixture
def allow_perms() -> AgentLockPermissions:
    return AgentLockPermissions(
        risk_level="low",
        requires_auth=False,
        allowed_roles=["analyst"],
    )


@pytest.fixture
def deny_perms() -> AgentLockPermissions:
    return AgentLockPermissions(
        risk_level="high",
        requires_auth=True,
        allowed_roles=["admin"],
    )


def make_tool(name: str = "greet", *, suffix: str = "") -> BaseTool:
    """Return a minimal `Tool` produced by `crewai.tools.tool`."""

    @tool(name)
    def _t(person: str) -> str:
        """Say hello to a person."""
        return f"hi {person}{suffix}"

    return _t


@pytest.fixture
def make_tool_factory() -> Any:
    return make_tool
