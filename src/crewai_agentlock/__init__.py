"""AgentLock authorization middleware for CrewAI tool calls."""

from __future__ import annotations

from crewai_agentlock._context import (
    AuthContext,
    Identity,
    IdentityResolver,
    get_active_context,
    resolve_context,
)
from crewai_agentlock._denial import DenialFormatter, default_denial_formatter
from crewai_agentlock.decorator import authorized_tool
from crewai_agentlock.registration import lock_agent, lock_crew, lock_tools
from crewai_agentlock.session import agentlock_session
from crewai_agentlock.wrapper import is_wrapped, wrap_tool

__version__ = "0.1.0"

__all__ = [
    "AuthContext",
    "DenialFormatter",
    "Identity",
    "IdentityResolver",
    "__version__",
    "agentlock_session",
    "authorized_tool",
    "default_denial_formatter",
    "get_active_context",
    "is_wrapped",
    "lock_agent",
    "lock_crew",
    "lock_tools",
    "resolve_context",
    "wrap_tool",
]
