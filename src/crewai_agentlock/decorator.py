"""``@authorized_tool`` decorator that yields an AgentLock-protected tool.

Same call signature as ``crewai.tools.tool`` plus AgentLock permission
fields, so it is a drop-in replacement for any tool that needs to be
gated.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agentlock import AgentLockPermissions, AuthorizationGate
from crewai.tools import BaseTool
from crewai.tools.base_tool import tool as _crewai_tool

from crewai_agentlock._context import IdentityResolver
from crewai_agentlock._core import build_permissions
from crewai_agentlock._denial import DenialFormatter
from crewai_agentlock.wrapper import wrap_tool


def authorized_tool(
    name_or_callable: str | Callable[..., Any] | None = None,
    *,
    gate: AuthorizationGate,
    permissions: AgentLockPermissions | dict[str, Any] | None = None,
    risk_level: str = "high",
    requires_auth: bool = True,
    allowed_roles: list[str] | None = None,
    rate_limit: dict[str, int] | None = None,
    data_policy: dict[str, Any] | None = None,
    scope: dict[str, Any] | None = None,
    audit: dict[str, Any] | None = None,
    session: dict[str, Any] | None = None,
    human_approval: dict[str, Any] | None = None,
    identity_resolver: IdentityResolver | None = None,
    formatter: DenialFormatter | None = None,
    raise_on_deny: bool = False,
    default_user_id: str = "",
    default_role: str = "",
    default_session_id: str = "",
    default_metadata: dict[str, Any] | None = None,
    result_as_answer: bool = False,
    max_usage_count: int | None = None,
) -> BaseTool | Callable[[Callable[..., Any]], BaseTool]:
    """Build a CrewAI tool whose calls route through an ``AuthorizationGate``.

    Mirrors ``crewai.tools.tool`` and adds AgentLock permissions. May be
    used as ``@authorized_tool(gate=...)`` or
    ``@authorized_tool("name", gate=..., allowed_roles=[...])``.

    Permissions come from ``permissions`` if supplied, otherwise from the
    individual keyword arguments.
    """
    perms = build_permissions(
        permissions,
        risk_level=risk_level,
        requires_auth=requires_auth,
        allowed_roles=allowed_roles,
        rate_limit=rate_limit,
        data_policy=data_policy,
        scope=scope,
        audit=audit,
        session=session,
        human_approval=human_approval,
    )

    def _finalise(inner: BaseTool) -> BaseTool:
        return wrap_tool(
            inner,
            gate,
            perms,
            identity_resolver=identity_resolver,
            formatter=formatter,
            raise_on_deny=raise_on_deny,
            default_user_id=default_user_id,
            default_role=default_role,
            default_session_id=default_session_id,
            default_metadata=default_metadata,
        )

    def _build_inner(func: Callable[..., Any], name: str | None) -> BaseTool:
        if name is not None:
            return _crewai_tool(  # type: ignore[no-any-return]
                name,
                result_as_answer=result_as_answer,
                max_usage_count=max_usage_count,
            )(func)
        return _crewai_tool(  # type: ignore[no-any-return]
            func.__name__,
            result_as_answer=result_as_answer,
            max_usage_count=max_usage_count,
        )(func)

    def _decorator(func: Callable[..., Any]) -> BaseTool:
        explicit_name = name_or_callable if isinstance(name_or_callable, str) else None
        return _finalise(_build_inner(func, explicit_name))

    # Bare ``@authorized_tool`` usage: first arg is the function itself.
    if callable(name_or_callable) and not isinstance(name_or_callable, str):
        return _decorator(name_or_callable)
    return _decorator
