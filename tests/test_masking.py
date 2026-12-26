"""Personal data never reaches Langfuse, while the user still sees it."""

import uuid

import pytest
from fakes import FakeToolModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool, ToolException, tool
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from pydantic import SecretStr

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.api import thread_config
from field_copilot.config import Settings
from field_copilot.masking import Masker
from field_copilot.models import Ticket
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import SeedData
from field_copilot.tools import build_tools
from field_copilot.tracing import Tracing, create_tracing
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.OTHER, needs_clarification=False)

# The customer of TCK-0001 in tests/data/seed.json
PHONE = "+30 690 000 0001"
NAME = "Maria Konstantinou"
ADDRESS = "Kifisias 120, Marousi"
PERSONAL_DATA = (PHONE, NAME, "Kifisias 120")


class LeakyRepository(InMemoryRepository):
    """A repository that puts personal data in its error message."""

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        raise ConnectionError(f"could not load {NAME}, {ADDRESS}, {PHONE}")


@pytest.fixture
def masker(repo: InMemoryRepository) -> Masker:
    return Masker(repo.all_customers())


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
def test_phone_numbers_are_masked(masker: Masker, phone: str) -> None:
    assert masker.mask_text(f"Call {phone}.") == "Call [phone]."


def test_a_phone_number_after_an_escaped_line_break_is_masked(
    masker: Masker,
) -> None:
    assert masker.mask_text(r'{"content": "Phone:\n6933283286"}') == (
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
        "C-1001",
        "Kifisias 1200",
        "Maria",
    ],
)
def test_other_text_stays_readable(masker: Masker, text: str) -> None:
    assert masker.mask_text(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"{NAME} lives at {ADDRESS}.", "[name] lives at [address]."),
        ("Go to Kifisias 120 now", "Go to [address] now"),
        ("MARIA KONSTANTINOU", "[name]"),
        (rf"Customer:\n{NAME}", r"Customer:\n[name]"),
    ],
)
def test_known_names_and_addresses_are_masked(
    masker: Masker, text: str, expected: str
) -> None:
    assert masker.mask_text(text) == expected


def test_without_customers_phone_numbers_are_still_masked() -> None:
    assert Masker([]).mask_text(f"{NAME}: {PHONE}") == f"{NAME}: [phone]"


def ask_for_ticket() -> AIMessage:
    """What the model says when it wants to read TCK-0001."""
    return AIMessage(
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


def run_traced(
    repo: InMemoryRepository, tracing: Tracing, tools: list[BaseTool], answer: str
) -> str:
    """Ask about TCK-0001 with tracing on, and return what the user sees."""
    user = repo.get_technician("T-01")
    assert user is not None
    agent = build_agent(
        model=FakeToolModel(messages=iter([ask_for_ticket(), AIMessage(answer)])),
        tools=tools,
        system_prompt="Test prompt.",
        analyse=lambda question, context: CLEAR,
        checkpointer=create_memory_checkpointer(),
    )
    try:
        result = agent.invoke(
            {"messages": [HumanMessage("Who is the customer of TCK-0001?")]},
            {**thread_config(user, "c1"), "callbacks": tracing.callbacks()},
        )
    finally:
        tracing.shutdown()
    return result["messages"][-1].text


def assert_no_personal_data(exporter: InMemorySpanExporter) -> None:
    """Neither the attributes nor the status of any span hold personal data."""
    spans = exporter.get_finished_spans()
    assert spans
    for span in spans:
        for value in PERSONAL_DATA:
            assert value not in str(span.attributes)
            assert value not in str(span.status.description)


def test_the_trace_has_no_personal_data_but_the_user_sees_it(
    repo: InMemoryRepository,
) -> None:
    exporter = InMemorySpanExporter()
    tracing = create_tracing(create_settings(), repo.all_customers(), exporter)
    assert tracing is not None
    user = repo.get_technician("T-01")
    assert user is not None
    answer = f"{NAME}, {ADDRESS}, {PHONE}"

    assert run_traced(repo, tracing, build_tools(repo, user), answer) == answer

    assert_no_personal_data(exporter)
    spans = {span.name: span for span in exporter.get_finished_spans()}
    tool_span = spans["get_ticket_details"].attributes or {}
    output = str(tool_span["langfuse.observation.output"])
    for expected in ("[name]", "[address]", "[phone]", "C-1001"):
        assert expected in output


def test_a_crash_leaves_no_personal_data_in_the_trace(
    repo: InMemoryRepository, seed: SeedData
) -> None:
    exporter = InMemorySpanExporter()
    tracing = create_tracing(create_settings(), repo.all_customers(), exporter)
    assert tracing is not None
    user = repo.get_technician("T-01")
    assert user is not None

    with pytest.raises(ConnectionError, match=NAME):
        run_traced(repo, tracing, build_tools(LeakyRepository(seed), user), "")

    assert_no_personal_data(exporter)
    spans = {span.name: span for span in exporter.get_finished_spans()}
    status = spans["get_ticket_details"].status
    assert status.status_code is StatusCode.ERROR
    assert status.description == "could not load [name], [address], [phone]"


def test_an_expected_failure_leaves_no_personal_data_in_the_trace(
    repo: InMemoryRepository,
) -> None:
    @tool
    def get_ticket_details(ticket_id: str) -> str:
        """Fail in the expected way, with personal data in the message."""
        raise ToolException(f"Error: {NAME} has no ticket {ticket_id}")

    get_ticket_details.handle_tool_error = True
    exporter = InMemorySpanExporter()
    tracing = create_tracing(create_settings(), repo.all_customers(), exporter)
    assert tracing is not None

    run_traced(repo, tracing, [get_ticket_details], "Sorry.")

    assert_no_personal_data(exporter)


def test_a_feedback_comment_is_masked(
    repo: InMemoryRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict[str, object] = {}

    def fake_create_score(self: Langfuse, **score: object) -> None:
        sent.update(score)

    monkeypatch.setattr(Langfuse, "create_score", fake_create_score)
    tracing = create_tracing(
        create_settings(), repo.all_customers(), InMemorySpanExporter()
    )
    assert tracing is not None
    user = repo.get_technician("T-01")
    assert user is not None

    tracing.record_feedback(
        tracing.new_trace_id(), user, helpful=False, comment=f"{NAME}: {PHONE} is wrong"
    )
    tracing.shutdown()

    assert sent["comment"] == "[name]: [phone] is wrong"
