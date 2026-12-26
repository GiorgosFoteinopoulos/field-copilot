"""Expected tool failures are reported to the model and marked as errors in traces."""

import uuid

import pytest
from fakes import FakeToolModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langfuse import get_client
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import SecretStr

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.config import Settings
from field_copilot.models import Ticket
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import SeedData
from field_copilot.tools import build_tools
from field_copilot.tracing import create_tracing_callbacks
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.OTHER, needs_clarification=False)


class BrokenRepository(InMemoryRepository):
    """A repository whose database has gone away."""

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        raise ConnectionError("database unreachable")


def ticket_details_call(ticket_id: str) -> dict[str, object]:
    return {
        "name": "get_ticket_details",
        "args": {"ticket_id": ticket_id},
        "id": "c1",
        "type": "tool_call",
    }


def get_ticket_details(repo: InMemoryRepository) -> BaseTool:
    user = repo.get_technician("T-01")
    assert user is not None
    return next(t for t in build_tools(repo, user) if t.name == "get_ticket_details")


def test_an_expected_failure_reaches_the_model_marked_as_an_error(
    repo: InMemoryRepository,
) -> None:
    message = get_ticket_details(repo).invoke(ticket_details_call("TCK-9999"))

    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    assert message.text == "Error: No ticket with id 'TCK-9999'"


def test_a_success_is_not_marked_as_an_error(repo: InMemoryRepository) -> None:
    message = get_ticket_details(repo).invoke(ticket_details_call("TCK-0001"))

    assert isinstance(message, ToolMessage)
    assert message.status == "success"


def test_an_unexpected_failure_is_not_hidden(seed: SeedData) -> None:
    broken = BrokenRepository(seed)

    with pytest.raises(ConnectionError, match="database unreachable"):
        get_ticket_details(broken).invoke(ticket_details_call("TCK-0001"))


def test_the_trace_shows_the_failed_tool_call_as_an_error(
    repo: InMemoryRepository,
) -> None:
    public_key = f"pk-lf-{uuid.uuid4()}"
    exporter = InMemorySpanExporter()
    settings = Settings(
        anthropic_api_key=SecretStr("sk-ant-test"),
        langfuse_public_key=public_key,
        langfuse_secret_key=SecretStr("sk-lf-test"),
    )
    user = repo.get_technician("T-01")
    assert user is not None
    ask = AIMessage(content="", tool_calls=[ticket_details_call("TCK-9999")])
    agent = build_agent(
        model=FakeToolModel(
            messages=iter([ask, AIMessage("That ticket does not exist.")])
        ),
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
        analyse=lambda question, context: CLEAR,
        checkpointer=create_memory_checkpointer(),
    ).with_config(
        {"callbacks": create_tracing_callbacks(settings, [], span_exporter=exporter)}
    )

    result = agent.invoke(
        {"messages": [HumanMessage("Show TCK-9999")]},
        {"configurable": {"thread_id": "t1"}},
    )
    get_client(public_key=public_key).shutdown()

    assert result["messages"][-1].text == "That ticket does not exist."
    spans = {span.name: span for span in exporter.get_finished_spans()}
    tool_span = spans["get_ticket_details"].attributes or {}
    assert tool_span["langfuse.observation.level"] == "ERROR"
    root = spans["LangGraph"].attributes or {}
    assert root.get("langfuse.observation.level") != "ERROR"
