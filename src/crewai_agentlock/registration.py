"""Bulk wrapping of CrewAI tools, agents, and crews."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agentlock import AgentLockPermissions, AuthorizationGate, ConfigurationError
from crewai.tools import BaseTool

from crewai_agentlock._context import IdentityResolver
from crewai_agentlock._denial import DenialFormatter
from crewai_agentlock.wrapper import wrap_tool

PermissionsArg = (
    AgentLockPermissions
    | dict[str, Any]
    | Mapping[str, AgentLockPermissions | dict[str, Any]]
    | None
)


def _is_per_tool_mapping(
    permissions: Any, tool_names: list[str]
) -> bool:
    """Return True if ``permissions`` looks like a name->perms mapping."""
    if isinstance(permissions, AgentLockPermissions):
        return False
    if not isinstance(permissions, Mapping) or not permissions:
        return False
    if not all(isinstance(k, str) for k in permissions):
        return False
    if not all(
        isinstance(v, AgentLockPermissions | dict) for v in permissions.values()
    ):
        return False
    # Must look like permissions for at least one tool, or be the special
    # all-tools wildcard. Otherwise treat as a single-permission dict.
    return "*" in permissions or any(name in permissions for name in tool_names)


def _resolve_per_tool_permissions(
    name: str,
    mapping: Mapping[str, AgentLockPermissions | dict[str, Any]],
) -> AgentLockPermissions | dict[str, Any] | None:
    if name in mapping:
        return mapping[name]
    if "*" in mapping:
        return mapping["*"]
    return None


def lock_tools(
    gate: AuthorizationGate,
    tools: list[Any],
    *,
    permissions: PermissionsArg = None,
    identity_resolver: IdentityResolver | None = None,
    formatter: DenialFormatter | None = None,
    raise_on_deny: bool = False,
    default_user_id: str = "",
    default_role: str = "",
    default_session_id: str = "",
    default_metadata: dict[str, Any] | None = None,
) -> list[Any]:
    """Wrap every ``BaseTool`` in ``tools`` with ``gate``.

    ``permissions`` may be:

    * ``None``: every ``BaseTool`` must already be registered on ``gate``.
      Anything missing raises ``ConfigurationError`` (deny by default).
    * An ``AgentLockPermissions`` instance or kwargs dict: applied to every
      tool.
    * A ``Mapping[str, AgentLockPermissions | dict]``: per-tool, with an
      optional ``"*"`` fallback for tools not listed by name. Tools without
      a matching entry and no ``"*"`` fallback raise ``ConfigurationError``.

    Non-``BaseTool`` entries pass through unchanged so callers can mix
    locked and unlocked tools (e.g. memory/knowledge utilities that are not
    invoked by the agent loop).
    """
    tool_names = [t.name for t in tools if isinstance(t, BaseTool)]
    per_tool = _is_per_tool_mapping(permissions, tool_names)

    out: list[Any] = []
    for entry in tools:
        if not isinstance(entry, BaseTool):
            out.append(entry)
            continue

        if per_tool:
            assert isinstance(permissions, Mapping)
            tool_perms = _resolve_per_tool_permissions(entry.name, permissions)
            if tool_perms is None:
                raise ConfigurationError(
                    f"Tool '{entry.name}' has no AgentLock permissions in the "
                    "mapping and no '*' fallback was provided. Tools without "
                    "permissions are denied by default."
                )
        elif permissions is None:
            if gate.get_permissions(entry.name) is None:
                raise ConfigurationError(
                    f"Tool '{entry.name}' has no AgentLock permissions. "
                    "Register it on the gate or pass permissions=...; tools "
                    "without permissions are denied by default."
                )
            tool_perms = gate.get_permissions(entry.name)
            assert tool_perms is not None
        else:
            tool_perms = permissions  # uniform single-permissions argument

        wrapped = wrap_tool(
            entry,
            gate,
            tool_perms,
            identity_resolver=identity_resolver,
            formatter=formatter,
            raise_on_deny=raise_on_deny,
            default_user_id=default_user_id,
            default_role=default_role,
            default_session_id=default_session_id,
            default_metadata=default_metadata,
        )
        out.append(wrapped)
    return out


def lock_agent(
    agent: Any,
    gate: AuthorizationGate,
    *,
    permissions: PermissionsArg = None,
    identity_resolver: IdentityResolver | None = None,
    formatter: DenialFormatter | None = None,
    raise_on_deny: bool = False,
    default_user_id: str = "",
    default_role: str = "",
    default_session_id: str = "",
    default_metadata: dict[str, Any] | None = None,
) -> Any:
    """Wrap ``agent.tools`` in place. Returns the same ``agent``."""
    current = list(getattr(agent, "tools", []) or [])
    agent.tools = lock_tools(
        gate,
        current,
        permissions=permissions,
        identity_resolver=identity_resolver,
        formatter=formatter,
        raise_on_deny=raise_on_deny,
        default_user_id=default_user_id,
        default_role=default_role,
        default_session_id=default_session_id,
        default_metadata=default_metadata,
    )
    return agent


def lock_crew(
    crew: Any,
    gate: AuthorizationGate,
    *,
    permissions: PermissionsArg = None,
    identity_resolver: IdentityResolver | None = None,
    formatter: DenialFormatter | None = None,
    raise_on_deny: bool = False,
    default_user_id: str = "",
    default_role: str = "",
    default_session_id: str = "",
    default_metadata: dict[str, Any] | None = None,
) -> Any:
    """Wrap every agent's tools across ``crew.agents``. Returns ``crew``.

    A single ``permissions`` argument is shared across the whole crew. Use
    a per-tool mapping to give different tools different permissions; the
    same mapping is consulted for every agent, so tools shared across
    agents only need one entry.
    """
    for agent in getattr(crew, "agents", []) or []:
        lock_agent(
            agent,
            gate,
            permissions=permissions,
            identity_resolver=identity_resolver,
            formatter=formatter,
            raise_on_deny=raise_on_deny,
            default_user_id=default_user_id,
            default_role=default_role,
            default_session_id=default_session_id,
            default_metadata=default_metadata,
        )
    return crew
