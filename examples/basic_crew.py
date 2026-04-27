"""End-to-end example: lock every tool across a CrewAI Crew.

Run directly with: ``python examples/basic_crew.py``. No LLM key needed.
The example exercises the wrapped tools by invoking them via CrewAI's own
``CrewStructuredTool.invoke`` path, which is the same path the agent loop
uses when the LLM emits a tool call.
"""

from __future__ import annotations

from agentlock import AgentLockPermissions, AuthorizationGate
from crewai import Agent, Crew, Task
from crewai.tools import tool

from crewai_agentlock import agentlock_session, lock_crew


@tool
def web_search(query: str) -> str:
    """Search the web for a query."""
    return f"results for {query}"


@tool
def write_summary(topic: str) -> str:
    """Produce a short summary on a topic."""
    return f"summary of {topic}"


def main() -> None:
    gate = AuthorizationGate()

    researcher = Agent(
        role="researcher",
        goal="find information",
        backstory="A researcher.",
        tools=[web_search, write_summary],
        allow_delegation=False,
    )
    writer = Agent(
        role="writer",
        goal="write summaries",
        backstory="A writer.",
        tools=[write_summary],
        allow_delegation=False,
    )

    crew = Crew(
        agents=[researcher, writer],
        tasks=[
            Task(description="research a topic", expected_output="notes", agent=researcher),
            Task(description="write a summary", expected_output="text", agent=writer),
        ],
    )

    lock_crew(
        crew,
        gate,
        permissions={
            "web_search": AgentLockPermissions(
                risk_level="medium",
                requires_auth=True,
                allowed_roles=["researcher"],
                rate_limit={"max_calls": 5, "window_seconds": 60},
            ),
            "write_summary": AgentLockPermissions(
                risk_level="low",
                requires_auth=True,
                allowed_roles=["researcher", "writer"],
            ),
        },
    )

    structured = {t.name: t.to_structured_tool() for t in researcher.tools}

    with agentlock_session(user_id="u1", role="researcher", session_id="s1"):
        print("researcher web_search:", structured["web_search"].invoke({"query": "rust"}))
        print("researcher write_summary:", structured["write_summary"].invoke({"topic": "rust"}))

    writer_tools = {t.name: t.to_structured_tool() for t in writer.tools}
    with agentlock_session(user_id="u2", role="writer", session_id="s2"):
        print("writer write_summary:", writer_tools["write_summary"].invoke({"topic": "rust"}))

    # Writer cannot call web_search even with the tool reference
    with agentlock_session(user_id="u2", role="writer", session_id="s2"):
        print(
            "writer attempting web_search:",
            structured["web_search"].invoke({"query": "rust"}),
        )


if __name__ == "__main__":
    main()
