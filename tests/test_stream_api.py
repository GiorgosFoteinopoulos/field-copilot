import json
from collections.abc import Iterator
from typing import Any

import pytest
from fakes import FakeToolModel
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from field_copilot.agent import CLARIFICATION_REQUEST, create_memory_checkpointer
from field_copilot.api import (
    app,
    get_analyse,
    get_chat_model,
    get_checkpointer,
    get_knowledge_base,
    get_repository,
)
from field_copilot.repository import InMemoryRepository
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.TICKET_DETAILS, needs_clarification=False)
VAGUE = QuestionAnalysis(intent=Intent.OTHER, needs_clarification=True)

ASK_TO_RESOLVE = AIMessage(
    content="",
    tool_calls=[
        {"name": "resolve_ticket", "args": {"ticket_id": "TCK-0001"}, "id": "c1"}
    ],
)


@pytest.fixture
def model() -> FakeToolModel:
    return FakeToolModel(messages=iter([]))


@pytest.fixture
def analysis() -> list[QuestionAnalysis]:
    return [CLEAR]


@pytest.fixture
def client(
    repo: InMemoryRepository, model: FakeToolModel, analysis: list[QuestionAnalysis]
) -> Iterator[TestClient]:
    checkpointer = create_memory_checkpointer()
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_checkpointer] = lambda: checkpointer
    app.dependency_overrides[get_knowledge_base] = lambda: None
    app.dependency_overrides[get_analyse] = lambda: lambda q, c: analysis[0]
    yield TestClient(app)
    app.dependency_overrides.clear()


def stream(client: TestClient, text: str) -> list[tuple[str, dict[str, Any]]]:
    """Send a message to /chat/stream and return the (event, data) pairs received."""
    response = client.post(
        "/chat/stream",
        json={"conversation_id": "c1", "message": text},
        headers={"X-User-Id": "T-01"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = []
    for block in response.text.strip().split("\n\n"):
        event_line, data_line = block.split("\n")
        event = event_line.removeprefix("event: ")
        data = json.loads(data_line.removeprefix("data: "))
        events.append((event, data))
    return events


def test_answer_arrives_in_pieces(client: TestClient, model: FakeToolModel) -> None:
    model.messages = iter([AIMessage("The OLT is degraded.")])

    events = stream(client, "Status?")

    tokens = [data["text"] for event, data in events if event == "token"]
    assert len(tokens) > 1
    assert "".join(tokens) == "The OLT is degraded."
    assert events[-1] == ("done", {})


def test_clarification_is_streamed_too(
    client: TestClient, analysis: list[QuestionAnalysis]
) -> None:
    analysis[0] = VAGUE

    events = stream(client, "Help")

    tokens = [data["text"] for event, data in events if event == "token"]
    assert "".join(tokens) == CLARIFICATION_REQUEST


def test_pending_action_is_announced(client: TestClient, model: FakeToolModel) -> None:
    model.messages = iter([ASK_TO_RESOLVE])
    model.disable_streaming = True

    events = stream(client, "Close TCK-0001")

    assert (
        "pending",
        {"actions": [{"tool": "resolve_ticket", "args": {"ticket_id": "TCK-0001"}}]},
    ) in events
    assert events[-1] == ("done", {})
