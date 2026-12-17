from collections.abc import Iterator

import pytest
from fakes import CountingFakeModel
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
from field_copilot.models import TicketStatus
from field_copilot.repository import InMemoryRepository
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.TICKET_DETAILS, needs_clarification=False)

ASK_TO_RESOLVE = AIMessage(
    content="",
    tool_calls=[
        {"name": "resolve_ticket", "args": {"ticket_id": "TCK-0001"}, "id": "c1"}
    ],
)


@pytest.fixture
def model() -> CountingFakeModel:
    return CountingFakeModel(messages=iter([]))


@pytest.fixture
def client(repo: InMemoryRepository, model: CountingFakeModel) -> Iterator[TestClient]:
    checkpointer = create_memory_checkpointer()
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_checkpointer] = lambda: checkpointer
    app.dependency_overrides[get_knowledge_base] = lambda: None
    app.dependency_overrides[get_analyse] = lambda: lambda question, context: CLEAR
    yield TestClient(app)
    app.dependency_overrides.clear()


def script(model: CountingFakeModel, *replies: AIMessage) -> None:
    model.messages = iter(replies)


def as_user(user_id: str) -> dict[str, str]:
    return {"X-User-Id": user_id}


def say(client: TestClient, user_id: str, conversation_id: str, text: str):
    return client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": text},
        headers=as_user(user_id),
    )


def answer(client: TestClient, user_id: str, conversation_id: str, approved: bool):
    return client.post(
        "/chat/approval",
        json={"conversation_id": conversation_id, "approved": approved},
        headers=as_user(user_id),
    )


def test_chat_returns_the_reply(client: TestClient, model: CountingFakeModel) -> None:
    script(model, AIMessage("Hello."))

    response = say(client, "T-01", "c1", "Hi")

    assert response.status_code == 200
    assert response.json() == {
        "conversation_id": "c1",
        "reply": "Hello.",
        "pending_actions": [],
        "trace_id": None,
    }


def test_same_conversation_is_remembered(
    client: TestClient, model: CountingFakeModel
) -> None:
    script(model, AIMessage("One."), AIMessage("Two."))

    say(client, "T-01", "c1", "First")
    say(client, "T-01", "c1", "Second")

    assert model.message_counts == [2, 4]


def test_users_do_not_share_conversations(
    client: TestClient, model: CountingFakeModel
) -> None:
    script(model, AIMessage("One."), AIMessage("Two."))

    say(client, "T-01", "c1", "First")
    say(client, "T-03", "c1", "First")

    assert model.message_counts == [2, 2]


def test_action_waits_for_approval_then_runs(
    client: TestClient, model: CountingFakeModel, repo: InMemoryRepository
) -> None:
    script(model, ASK_TO_RESOLVE, AIMessage("Resolved."))

    waiting = say(client, "T-01", "c1", "It's fixed, close it")
    assert waiting.json()["reply"] is None
    assert waiting.json()["pending_actions"] == [
        {"tool": "resolve_ticket", "args": {"ticket_id": "TCK-0001"}}
    ]

    done = answer(client, "T-01", "c1", approved=True)
    assert done.json()["reply"] == "Resolved."

    ticket = repo.get_ticket("TCK-0001")
    assert ticket is not None
    assert ticket.status is TicketStatus.RESOLVED


def test_new_message_while_waiting_is_a_conflict(
    client: TestClient, model: CountingFakeModel
) -> None:
    script(model, ASK_TO_RESOLVE)
    say(client, "T-01", "c1", "It's fixed, close it")

    assert say(client, "T-01", "c1", "Hello?").status_code == 409


def test_approval_without_pending_action_is_a_conflict(client: TestClient) -> None:
    assert answer(client, "T-01", "c1", approved=True).status_code == 409


def test_empty_message_is_rejected(client: TestClient) -> None:
    assert say(client, "T-01", "c1", "").status_code == 422
