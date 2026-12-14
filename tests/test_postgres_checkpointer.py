"""Conversations stored in PostgreSQL survive a restart of the application."""

import uuid
from collections.abc import Iterator
from contextlib import contextmanager

from fakes import FakeToolModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from field_copilot.agent import build_agent
from field_copilot.models import TicketStatus
from field_copilot.postgres import create_pool, create_postgres_checkpointer
from field_copilot.repository import InMemoryRepository
from field_copilot.tools import TOOLS_NEEDING_APPROVAL, build_tools
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.TICKET_DETAILS, needs_clarification=False)

ASK_TO_RESOLVE = AIMessage(
    content="",
    tool_calls=[
        {"name": "resolve_ticket", "args": {"ticket_id": "TCK-0001"}, "id": "c1"}
    ],
)


def new_thread() -> RunnableConfig:
    """A thread id that no earlier test run has used."""
    return {"configurable": {"thread_id": f"test-{uuid.uuid4()}"}}


@contextmanager
def running_app(
    database_url: str, repo: InMemoryRepository, replies: list[AIMessage]
) -> Iterator[CompiledStateGraph]:
    """Start the agent with a brand-new checkpointer, as after a restart."""
    user = repo.get_technician("T-01")
    assert user is not None
    with create_pool(database_url) as pool:
        yield build_agent(
            model=FakeToolModel(messages=iter(replies)),
            tools=build_tools(repo, user),
            system_prompt="Test prompt.",
            analyse=lambda question, context: CLEAR,
            checkpointer=create_postgres_checkpointer(pool),
            needs_approval=TOOLS_NEEDING_APPROVAL,
        )


def test_conversation_survives_a_restart(
    test_database_url: str, repo: InMemoryRepository
) -> None:
    config = new_thread()

    with running_app(test_database_url, repo, [AIMessage("One.")]) as agent:
        agent.invoke({"messages": [HumanMessage("First")]}, config)

    with running_app(test_database_url, repo, [AIMessage("Two.")]) as agent:
        result = agent.invoke({"messages": [HumanMessage("Second")]}, config)

    assert [m.text for m in result["messages"]] == ["First", "One.", "Second", "Two."]


def test_pending_approval_survives_a_restart(
    test_database_url: str, repo: InMemoryRepository
) -> None:
    config = new_thread()

    with running_app(test_database_url, repo, [ASK_TO_RESOLVE]) as agent:
        agent.invoke({"messages": [HumanMessage("It's fixed")]}, config)

    with running_app(test_database_url, repo, [AIMessage("Resolved.")]) as agent:
        assert agent.get_state(config).next == ("approve",)
        result = agent.invoke(Command(resume=True), config)

    assert result["messages"][-1].text == "Resolved."
    ticket = repo.get_ticket("TCK-0001")
    assert ticket is not None
    assert ticket.status is TicketStatus.RESOLVED
