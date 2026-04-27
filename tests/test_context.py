"""Tests for ``crewai_agentlock._context``."""

from __future__ import annotations

from typing import Any

from crewai_agentlock._context import (
    AuthContext,
    Identity,
    get_active_context,
    merge,
    reset_active_context,
    resolve_context,
    set_active_context,
)


def test_identity_is_alias_of_authcontext():
    assert Identity is AuthContext


def test_active_context_default_is_none():
    assert get_active_context() is None


def test_active_context_set_and_reset():
    token = set_active_context(AuthContext(user_id="u", role="r"))
    try:
        active = get_active_context()
        assert active is not None
        assert active.user_id == "u"
        assert active.role == "r"
    finally:
        reset_active_context(token)
    assert get_active_context() is None


def test_merge_primary_overrides_per_field():
    a = AuthContext(user_id="alice", metadata={"k": 1})
    b = AuthContext(user_id="bob", role="admin", metadata={"k": 2, "j": 3})
    merged = merge(a, b)
    assert merged.user_id == "alice"
    assert merged.role == "admin"
    assert merged.metadata == {"k": 1, "j": 3}


def test_resolve_context_uses_defaults_when_no_active():
    defaults = AuthContext(user_id="default-user", role="reader")
    out = resolve_context(tool=None, kwargs={}, defaults=defaults)
    assert out.user_id == "default-user"
    assert out.role == "reader"


def test_resolve_context_active_overrides_defaults():
    defaults = AuthContext(user_id="default-user", role="reader")
    token = set_active_context(AuthContext(user_id="alice", session_id="s"))
    try:
        out = resolve_context(tool=None, kwargs={}, defaults=defaults)
    finally:
        reset_active_context(token)
    assert out.user_id == "alice"
    assert out.role == "reader"  # not set by active so defaults wins
    assert out.session_id == "s"


def test_resolve_context_resolver_wins():
    def resolver(tool: Any, kwargs: dict[str, Any]) -> AuthContext:
        return AuthContext(user_id="from-resolver", role="root")

    defaults = AuthContext(user_id="default", role="reader")
    token = set_active_context(AuthContext(user_id="active"))
    try:
        out = resolve_context(
            tool=None, kwargs={}, resolver=resolver, defaults=defaults
        )
    finally:
        reset_active_context(token)
    assert out.user_id == "from-resolver"
    assert out.role == "root"


def test_resolve_context_metadata_merges():
    defaults = AuthContext(metadata={"a": 1})
    token = set_active_context(AuthContext(metadata={"b": 2}))
    try:
        out = resolve_context(tool=None, kwargs={}, defaults=defaults)
    finally:
        reset_active_context(token)
    assert out.metadata == {"a": 1, "b": 2}
