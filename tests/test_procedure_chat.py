"""A how-to question travels through the API, the agent and the procedure tool."""

from collections.abc import Iterator

import pytest
from fakes import FakeKnowledgeBase, FakeToolModel
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from field_copilot.agent import create_memory_checkpointer
from field_copilot.api import (
    app,
    get_analyse,
    get_chat_model,
    get_checkpointer,
    get_knowledge_base,
    get_repository,
)
from field_copilot.knowledge import SearchHit
from field_copilot.models import Role
from field_copilot.repository import InMemoryRepository
from field_copilot.understanding import Intent, QuestionAnalysis

HOW_TO = QuestionAnalysis(intent=Intent.PROCEDURE, needs_clarification=False)

HIT = SearchHit(
    procedure_id="ont-red-los",
    title="Red LOS light on a fibre ONT",
    section="Steps",
    content="3. Clean both connectors with a one-click fibre cleaner.",
    distance=0.2,
)

SEARCH = AIMessage(
    content="",
    tool_calls=[
        {"name": "search_procedures", "args": {"question": "red LOS light"}, "id": "s1"}
    ],
)
ANSWER = AIMessage("Clean both connectors (from: Red LOS light on a fibre ONT).")


@pytest.fixture
def knowledge() -> FakeKnowledgeBase:
    return FakeKnowledgeBase([HIT])


@pytest.fixture
def client(
    repo: InMemoryRepository, knowledge: FakeKnowledgeBase
) -> Iterator[TestClient]:
    model = FakeToolModel(messages=iter([SEARCH, ANSWER]))
    checkpointer = create_memory_checkpointer()
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_checkpointer] = lambda: checkpointer
    app.dependency_overrides[get_analyse] = lambda: lambda question, context: HOW_TO
    app.dependency_overrides[get_knowledge_base] = lambda: knowledge
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_how_to_question_is_answered_from_the_procedures(
    client: TestClient, knowledge: FakeKnowledgeBase
) -> None:
    response = client.post(
        "/chat",
        json={"conversation_id": "h1", "message": "The ONT shows a red LOS light"},
        headers={"X-User-Id": "T-01"},
    )

    assert response.status_code == 200
    assert response.json()["reply"] == ANSWER.text
    assert knowledge.searches == [("red LOS light", Role.FIELD_TECHNICIAN)]
