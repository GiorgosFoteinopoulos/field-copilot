"""Phone numbers never reach Langfuse, while the user still sees them."""

import uuid

import pytest
from fakes import FakeToolModel
from langchain_core.messages import AIMessage, HumanMessage
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import SecretStr

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.api import thread_config
from field_copilot.config import Settings
from field_copilot.masking import mask_text
from field_copilot.repository import InMemoryRepository
from field_copilot.tools import build_tools
from field_copilot.tracing import create_tracing
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.OTHER, needs_clarification=False)
PHONE = "+30 690 000 0001"  # the customer of TCK-0001 in tests/data/seed.json


def create_settings() -> Settings:
    """Settings with Langfuse keys of their own, so each test gets a new client."""
    return Settings(
        anthropic_api_key=SecretStr("sk-ant-test"),
        langfuse_public_key=f"pk-lf-{uuid.uuid4()}",
        langfuse_secret_key=SecretStr("sk-lf-test"),
        environment="test",
        release="abc1234",
    )


@pytest.mark.parametrize(
    "phone",
    [
        "+30 690 000 0001",
        "+30 693 3283286",
        "+306933283286",
        "0030 693 328 3286",
        "693-328-3286",
        "6933283286",
        "210 000 0002",
        "2310 123456",
    ],
)
def test_phone_numbers_are_masked(phone: str) -> None:
    assert mask_text(f"Call {phone}.") == "Call [phone]."


def test_a_phone_number_after_an_escaped_line_break_is_masked() -> None:
    assert mask_text(r'{"content": "Phone:\n6933283286"}') == (
        r'{"content": "Phone:\n[phone]"}'
    )


@pytest.mark.parametrize(
    "text",
    [
        "TCK-0001",
        "NE-CAB-245",
        "2026-12-10T08:15:00+02:00",
        "2026-12-10 08:15",
        "0.0002345678901",
        "21345678-1234-4234-8234-216933283286",
        "Fiber 1000",
    ],
)
def test_other_numbers_stay_readable(text: str) -> None:
    assert mask_text(text) == text


def test_the_trace_has_no_phone_number_but_the_user_sees_it(
    repo: InMemoryRepository,
) -> None:
    exporter = InMemorySpanExporter()
    tracing = create_tracing(create_settings(), span_exporter=exporter)
    assert tracing is not None
    user = repo.get_technician("T-01")
    assert user is not None
    ask = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_ticket_details",
                "args": {"ticket_id": "TCK-0001"},
                "id": "c1",
                "type": "tool_call",
            }
        ],
    )
    agent = build_agent(
        model=FakeToolModel(messages=iter([ask, AIMessage(f"Call {PHONE}.")])),
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
        analyse=lambda question, context: CLEAR,
        checkpointer=create_memory_checkpointer(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage("Phone number for TCK-0001?")]},
        {**thread_config(user, "c1"), "callbacks": tracing.callbacks()},
    )
    tracing.shutdown()

    assert result["messages"][-1].text == f"Call {PHONE}."
    spans = {span.name: span for span in exporter.get_finished_spans()}
    tool_span = spans["get_ticket_details"].attributes or {}
    assert "[phone]" in str(tool_span["langfuse.observation.output"])
    for span in spans.values():
        assert PHONE not in str(span.attributes)


def test_a_feedback_comment_is_masked(
    repo: InMemoryRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict[str, object] = {}

    def fake_create_score(self: Langfuse, **score: object) -> None:
        sent.update(score)

    monkeypatch.setattr(Langfuse, "create_score", fake_create_score)
    tracing = create_tracing(create_settings(), span_exporter=InMemorySpanExporter())
    assert tracing is not None
    user = repo.get_technician("T-01")
    assert user is not None

    tracing.record_feedback(
        tracing.new_trace_id(), user, helpful=False, comment=f"{PHONE} is wrong"
    )
    tracing.shutdown()

    assert sent["comment"] == "[phone] is wrong"
