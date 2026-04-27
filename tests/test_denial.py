"""Tests for ``crewai_agentlock._denial``."""

from __future__ import annotations

from agentlock import AuthResult, DecisionType

from crewai_agentlock._denial import default_denial_formatter


def _denied(**denial: object) -> AuthResult:
    return AuthResult(
        allowed=False,
        decision=DecisionType.DENY,
        denial=denial,
        audit_id="audit-123",
    )


def test_format_includes_reason_and_audit_id():
    out = default_denial_formatter(
        "send_email",
        _denied(
            reason="insufficient_role",
            detail="role 'analyst' may not call this tool",
            suggestion="elevate to 'admin'",
        ),
    )
    assert "Tool 'send_email' denied" in out
    assert "decision=deny" in out
    assert "reason=insufficient_role" in out
    assert "role 'analyst' may not call this tool" in out
    assert "elevate to 'admin'" in out
    assert "audit_id=audit-123" in out


def test_format_handles_minimal_denial():
    result = AuthResult(
        allowed=False,
        decision=DecisionType.DENY,
        denial={},
        audit_id="",
    )
    out = default_denial_formatter("t", result)
    assert "Tool 't' denied" in out
    assert "reason=denied" in out


def test_deferral_id_short_circuits_message():
    result = AuthResult(
        allowed=False,
        decision=DecisionType.DEFER,
        denial={"reason": "first_call_high_risk", "detail": "ignored"},
        deferral_id="defer-7",
    )
    out = default_denial_formatter("payments", result)
    assert "deferred" in out
    assert "defer-7" in out
    # Detail field is not surfaced in the deferral branch
    assert "ignored" not in out


def test_stepup_request_id_short_circuits_message():
    result = AuthResult(
        allowed=False,
        decision=DecisionType.STEP_UP,
        denial={"reason": "post_denial_retry"},
        stepup_request_id="step-42",
    )
    out = default_denial_formatter("delete_record", result)
    assert "step-up" in out
    assert "step-42" in out


def test_format_returns_string_protocol_compatible():
    result = _denied(reason="rate_limited", detail="too fast", suggestion="wait 60s")
    out = default_denial_formatter("scrape", result)
    assert isinstance(out, str)
    assert out.endswith(".")
