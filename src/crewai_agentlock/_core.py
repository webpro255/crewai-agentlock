"""Shared helpers for permission normalisation and gate registration."""

from __future__ import annotations

from typing import Any

from agentlock import AgentLockPermissions, AuthorizationGate


def build_permissions(
    permissions: AgentLockPermissions | dict[str, Any] | None,
    *,
    risk_level: str = "high",
    requires_auth: bool = True,
    allowed_roles: list[str] | None = None,
    rate_limit: dict[str, int] | None = None,
    data_policy: dict[str, Any] | None = None,
    scope: dict[str, Any] | None = None,
    audit: dict[str, Any] | None = None,
    session: dict[str, Any] | None = None,
    human_approval: dict[str, Any] | None = None,
) -> AgentLockPermissions:
    """Normalise a permissions argument into an ``AgentLockPermissions`` instance.

    If ``permissions`` is already an ``AgentLockPermissions`` it is returned
    unchanged. A dict is passed straight to the constructor. Otherwise the
    individual keyword overrides are assembled into one.
    """
    if isinstance(permissions, AgentLockPermissions):
        return permissions
    if isinstance(permissions, dict):
        return AgentLockPermissions(**permissions)

    payload: dict[str, Any] = {
        "risk_level": risk_level,
        "requires_auth": requires_auth,
    }
    if allowed_roles is not None:
        payload["allowed_roles"] = allowed_roles
    if rate_limit is not None:
        payload["rate_limit"] = rate_limit
    if data_policy is not None:
        payload["data_policy"] = data_policy
    if scope is not None:
        payload["scope"] = scope
    if audit is not None:
        payload["audit"] = audit
    if session is not None:
        payload["session"] = session
    if human_approval is not None:
        payload["human_approval"] = human_approval
    return AgentLockPermissions(**payload)


def coerce_permissions(
    permissions: AgentLockPermissions | dict[str, Any],
) -> AgentLockPermissions:
    """Return ``permissions`` as an ``AgentLockPermissions`` instance.

    Accepts either an instance or a kwargs dict. Raises ``TypeError`` for
    anything else so callers fail fast at registration time.
    """
    if isinstance(permissions, AgentLockPermissions):
        return permissions
    if isinstance(permissions, dict):
        return AgentLockPermissions(**permissions)
    raise TypeError(
        f"permissions must be AgentLockPermissions or dict, got {type(permissions).__name__}"
    )


def register_if_needed(
    gate: AuthorizationGate,
    tool_name: str,
    permissions: AgentLockPermissions,
) -> None:
    """Register ``tool_name`` on ``gate`` if it is not already registered."""
    if gate.get_permissions(tool_name) is None:
        gate.register_tool(tool_name, permissions)
