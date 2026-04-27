"""Format AgentLock decisions as strings the CrewAI loop can read.

CrewAI's tool-use loop already round-trips tool failures back to the model
as plain text. We follow the same convention as ``openai-agentlock``: turn
non-ALLOW ``AuthResult`` values into a structured one-line message that
includes the reason code, audit id, and any deferral / step-up identifier.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agentlock import AuthResult


@runtime_checkable
class DenialFormatter(Protocol):
    """Turn a non-ALLOW ``AuthResult`` into a string tool output."""

    def __call__(self, tool_name: str, result: AuthResult) -> str: ...


def _get(d: dict[str, Any] | None, key: str, default: str = "") -> str:
    if not d:
        return default
    val = d.get(key, default)
    return str(val) if val is not None else default


def default_denial_formatter(tool_name: str, result: AuthResult) -> str:
    """Default string rendering of a non-ALLOW decision.

    Format keeps reason codes verbatim from AgentLock so downstream prompts
    and analytics can branch on them. ``deferral_id`` and ``stepup_request_id``
    are surfaced explicitly because they carry the out-of-band approval
    handle the operator needs to resolve.
    """
    decision = getattr(result.decision, "value", str(result.decision))

    if result.deferral_id:
        return (
            f"Tool '{tool_name}' deferred (id={result.deferral_id}). "
            "Awaiting out-of-band approval before the call can proceed."
        )
    if result.stepup_request_id:
        return (
            f"Tool '{tool_name}' requires step-up authentication "
            f"(request_id={result.stepup_request_id})."
        )

    denial = result.denial or {}
    reason = _get(denial, "reason", "denied")
    detail = _get(denial, "detail")
    suggestion = _get(denial, "suggestion")

    parts = [f"Tool '{tool_name}' denied (decision={decision}, reason={reason})"]
    if detail:
        parts.append(detail)
    if suggestion:
        parts.append(suggestion)
    if result.audit_id:
        parts.append(f"audit_id={result.audit_id}")
    return ". ".join(parts) + "."
