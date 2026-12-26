"""Every answer comes with a trace id, and feedback is attached to that trace."""

from collections.abc import Iterator

import pytest
from fakes import FakeToolModel
from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage

from field_copilot.agent import create_memory_checkpointer
from field_copilot.api import (
    app,
    get_analyse,
    get_chat_model,
    get_checkpointer,
    get_knowledge_base,
    get_repository,
    get_tracing,
)
from field_copilot.masking import Masker
from field_copilot.models import Technician
from field_copilot.repository import InMemoryRepository
from field_copilot.tracing import Tracing
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.OTHER, needs_clarification=False)
TRACE_ID = "0123456789abcdef0123456789abcdef"


class FakeTracing(Tracing):
    """Hands out a known trace id and records feedback instead of sending it."""

    def __init__(self) -> None:
        super().__init__(public_key="pk-lf-fake", masker=Masker([]))
        self.traced_runs: list[str | None] = []
        self.feedback: list[tuple[str, str, bool, str | None]] = []

    def new_trace_id(self) -> str:
        return TRACE_ID

    def callbacks(self, trace_id: str | None = None) -> list[BaseCallbackHandler]:
        self.traced_runs.append(trace_id)
        return []

    def record_feedback(
        self, trace_id: str, user: Technician, helpful: bool, comment: str | None
    ) -> None:
        self.feedback.append((trace_id, user.id, helpful, comment))


@pytest.fixture
def tracing() -> FakeTracing:
    return FakeTracing()


@pytest.fixture
def client(repo: InMemoryRepository, tracing: FakeTracing) -> Iterator[TestClient]:
    model = FakeToolModel(messages=iter([AIMessage("Hello.")]))
    checkpointer = create_memory_checkpointer()
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_checkpointer] = lambda: checkpointer
    app.dependency_overrides[get_knowledge_base] = lambda: None
    app.dependency_overrides[get_analyse] = lambda: lambda question, context: CLEAR
    app.dependency_overrides[get_tracing] = lambda: tracing
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_an_answer_comes_with_its_trace_id(
    client: TestClient, tracing: FakeTracing
) -> None:
    response = client.post(
        "/chat",
        json={"conversation_id": "f1", "message": "Hi"},
        headers={"X-User-Id": "T-01"},
    )

    assert response.json()["trace_id"] == TRACE_ID
    assert tracing.traced_runs == [TRACE_ID]


def test_feedback_is_attached_to_the_trace(
    client: TestClient, tracing: FakeTracing
) -> None:
    response = client.post(
        "/chat/feedback",
        json={"trace_id": TRACE_ID, "helpful": False, "comment": "Wrong procedure"},
        headers={"X-User-Id": "T-01"},
    )

    assert response.status_code == 204
    assert tracing.feedback == [(TRACE_ID, "T-01", False, "Wrong procedure")]


def test_feedback_needs_a_valid_trace_id(client: TestClient) -> None:
    response = client.post(
        "/chat/feedback",
        json={"trace_id": "not-a-trace", "helpful": True},
        headers={"X-User-Id": "T-01"},
    )

    assert response.status_code == 422


def test_feedback_without_tracing_is_unavailable(client: TestClient) -> None:
    app.dependency_overrides[get_tracing] = lambda: None

    response = client.post(
        "/chat/feedback",
        json={"trace_id": TRACE_ID, "helpful": True},
        headers={"X-User-Id": "T-01"},
    )

    assert response.status_code == 503
