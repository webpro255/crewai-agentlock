"""Tests for ``crewai_agentlock.registration``."""

from __future__ import annotations

import pytest
from agentlock import AuthorizationGate, ConfigurationError
from crewai.tools import BaseTool, tool

from crewai_agentlock.registration import lock_agent, lock_crew, lock_tools
from crewai_agentlock.session import agentlock_session
from crewai_agentlock.wrapper import is_wrapped


def _make(name: str) -> BaseTool:
    @tool(name)
    def _t(x: str) -> str:
        """Echo the value."""
        return f"{name}:{x}"

    return _t


class _StubAgent:
    def __init__(self, tools: list) -> None:
        self.tools = tools


class _StubCrew:
    def __init__(self, agents: list) -> None:
        self.agents = agents


def test_lock_tools_uniform_permissions(gate, allow_perms):
    tools = [_make("a"), _make("b")]
    locked = lock_tools(
        gate,
        tools,
        permissions=allow_perms,
        default_role="analyst",
    )
    assert all(is_wrapped(t) for t in locked)
    assert {t.name for t in locked} == {"a", "b"}
    assert locked[0].run(x="hi") == "a:hi"


def test_lock_tools_per_tool_mapping(gate, allow_perms, deny_perms):
    tools = [_make("ok"), _make("blocked")]
    locked = lock_tools(
        gate,
        tools,
        permissions={"ok": allow_perms, "blocked": deny_perms},
        default_role="analyst",
    )
    assert locked[0].run(x="hi") == "ok:hi"
    assert "denied" in locked[1].run(x="hi")


def test_lock_tools_per_tool_mapping_with_wildcard(gate, allow_perms, deny_perms):
    tools = [_make("known"), _make("other")]
    locked = lock_tools(
        gate,
        tools,
        permissions={"known": allow_perms, "*": deny_perms},
        default_role="analyst",
    )
    assert locked[0].run(x="hi") == "known:hi"
    assert "denied" in locked[1].run(x="hi")


def test_missing_permissions_raises(gate):
    with pytest.raises(ConfigurationError):
        lock_tools(gate, [_make("lonely")], permissions=None)


def test_pre_registered_without_permissions_works(allow_perms):
    fresh_gate = AuthorizationGate()
    fresh_gate.register_tool("preregistered", allow_perms)
    locked = lock_tools(
        fresh_gate,
        [_make("preregistered")],
        permissions=None,
        default_role="analyst",
    )
    assert locked[0].run(x="hi") == "preregistered:hi"


def test_per_tool_mapping_missing_entry_raises(gate, allow_perms):
    with pytest.raises(ConfigurationError):
        lock_tools(
            gate,
            [_make("a"), _make("b")],
            permissions={"a": allow_perms},  # no entry for 'b' and no '*'
        )


def test_non_basetool_entries_pass_through(gate, allow_perms):
    placeholder = object()
    locked = lock_tools(
        gate,
        [_make("real"), placeholder],
        permissions=allow_perms,
        default_role="analyst",
    )
    assert is_wrapped(locked[0])
    assert locked[1] is placeholder


def test_lock_agent_mutates_tools_in_place(gate, allow_perms):
    agent = _StubAgent([_make("t1")])
    same = lock_agent(agent, gate, permissions=allow_perms, default_role="analyst")
    assert same is agent
    assert is_wrapped(agent.tools[0])


def test_lock_crew_wraps_every_agent(gate, allow_perms, deny_perms):
    a1 = _StubAgent([_make("shared")])
    a2 = _StubAgent([_make("shared"), _make("solo")])
    crew = _StubCrew([a1, a2])

    same = lock_crew(
        crew,
        gate,
        permissions={"shared": allow_perms, "solo": deny_perms},
    )
    assert same is crew
    assert all(is_wrapped(t) for agent in crew.agents for t in agent.tools)

    with agentlock_session(user_id="u", role="analyst"):
        assert a1.tools[0].run(x="hi") == "shared:hi"
        assert a2.tools[0].run(x="hi") == "shared:hi"
        assert "denied" in a2.tools[1].run(x="hi")


def test_lock_crew_handles_empty_agents(gate, allow_perms):
    crew = _StubCrew(agents=[])
    same = lock_crew(crew, gate, permissions=allow_perms)
    assert same is crew
