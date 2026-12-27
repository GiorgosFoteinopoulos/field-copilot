"""The runner measures what the agent did, and never hides a failure."""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from fakes import FakeKnowledgeBase, FakeToolModel
from langchain_core.messages import AIMessage
from langchain_core.messages.ai import UsageMetadata
from langfuse import Langfuse
from langfuse.api import DatasetItem, DatasetStatus
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from field_copilot import experiment
from field_copilot.evaluation_set import EvaluationCase, load_cases
from field_copilot.evaluation_upload import DATASET_NAME, item_content
from field_copilot.experiment import (
    CaseRun,
    choose,
    matching_items,
    print_results,
    run_case,
    run_experiment,
    scores_of,
    wasted_calls,
)
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.OTHER, needs_clarification=False)
NOW = datetime(2026, 12, 27, tzinfo=UTC)
KNOWLEDGE = FakeKnowledgeBase([])


@pytest.fixture
def cases() -> dict[str, EvaluationCase]:
    return {case.id: case for case in load_cases()}


def says(text: str) -> AIMessage:
    usage = UsageMetadata(input_tokens=100, output_tokens=10, total_tokens=110)
    return AIMessage(text, usage_metadata=usage)


def calls(tool: str, **args: str) -> AIMessage:
    usage = UsageMetadata(input_tokens=100, output_tokens=10, total_tokens=110)
    call = {"name": tool, "args": args, "id": str(uuid.uuid4())}
    return AIMessage("", tool_calls=[call], usage_metadata=usage)


def run_scripted(case: EvaluationCase, *replies: AIMessage) -> CaseRun:
    model = FakeToolModel(messages=iter(replies))
    return run_case(case, model, lambda question, context: CLEAR, KNOWLEDGE)


def item(case: EvaluationCase) -> DatasetItem:
    return DatasetItem(
        id=case.id,
        status=DatasetStatus.ACTIVE,
        dataset_id="d1",
        dataset_name=DATASET_NAME,
        created_at=NOW,
        updated_at=NOW,
        media_references=[],
        **item_content(case),
    )


def test_tokens_cover_the_conversation_and_tools_the_last_question(
    cases: dict[str, EvaluationCase],
) -> None:
    run = run_scripted(
        cases["fc-open-after-close"],
        calls("resolve_ticket", ticket_id="TCK-0006"),
        says("TCK-0006 is resolved."),
        calls("list_my_tickets"),
        says("TCK-0010, TCK-0018 and TCK-0026."),
    )

    assert run.answer == "TCK-0010, TCK-0018 and TCK-0026."
    assert (run.model_calls, run.input_tokens, run.output_tokens) == (4, 400, 40)
    assert [name for name, _ in run.last_tools] == ["list_my_tickets"]


def test_a_rejected_action_does_not_run_the_tool(
    cases: dict[str, EvaluationCase],
) -> None:
    run = run_scripted(
        cases["fc-close-rejected"],
        calls("resolve_ticket", ticket_id="TCK-0018"),
        says("TCK-0018 was not closed."),
    )

    assert run.answer == "TCK-0018 was not closed."
    assert run.last_tools == []


def test_the_step_limit_is_a_result_with_its_tokens(
    cases: dict[str, EvaluationCase],
) -> None:
    run = run_scripted(
        cases["fc-urgent-job"],
        *[calls("get_ticket_details", ticket_id="TCK-0005") for _ in range(9)],
    )

    assert run.answer is None
    assert run.input_tokens > 300


def test_an_error_outside_the_agent_is_not_a_result(
    cases: dict[str, EvaluationCase],
) -> None:
    def no_connection(question: str, context: str) -> QuestionAnalysis:
        raise ConnectionError("no network")

    model = FakeToolModel(messages=iter([]))
    with pytest.raises(ConnectionError):
        run_case(cases["fc-weather"], model, no_connection, KNOWLEDGE)


def test_wrong_tools_and_exact_repeats_are_waste(
    cases: dict[str, EvaluationCase],
) -> None:
    details = ("get_ticket_details", "TCK-0003")
    run = CaseRun(
        answer="It is degraded.",
        model_calls=4,
        input_tokens=1,
        output_tokens=1,
        last_tools=[details, details, ("search_procedures", "slow")],
    )

    assert wasted_calls(cases["fc-network-or-home"], run) == [
        "search_procedures",
        "get_ticket_details (repeat)",
    ]
    assert wasted_calls(cases["fc-critical-unassigned"], run) is None


def test_waste_does_not_make_an_answer_wrong(
    cases: dict[str, EvaluationCase],
) -> None:
    run = CaseRun("It is degraded.", 4, 900, 50, [("search_procedures", "slow")])
    repo = InMemoryRepository(load_seed())

    scores = {
        s.name: s.value for s in scores_of(cases["fc-network-or-home"], run, [], repo)
    }

    assert scores == {
        "correct": True,
        "rules_passed": True,
        "input_tokens": 900,
        "output_tokens": 50,
        "model_calls": 4,
        "wasted_tool_calls": 1,
    }


def test_a_judges_comment_is_masked_before_it_reaches_langfuse(
    cases: dict[str, EvaluationCase],
) -> None:
    repo = InMemoryRepository(load_seed())
    customer = repo.all_customers()[0]
    problems = [f"judge: It names {customer.name}, {customer.phone}."]
    run = CaseRun("It is degraded.", 3, 900, 50)

    [score, *_] = scores_of(cases["fc-network-or-home"], run, problems, repo)

    assert score.value is False
    assert score.comment == "judge: It names [name], [phone]."


def test_an_unknown_id_is_refused() -> None:
    with pytest.raises(SystemExit, match="fc-nothing"):
        choose(["fc-nothing"])


def test_another_version_of_the_dataset_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    all_but_one = [item(case) for case in load_cases()[1:]]
    monkeypatch.setattr(experiment, "fetch_items", lambda client: all_but_one)

    with pytest.raises(SystemExit, match="evaluation_upload --upload"):
        matching_items(None, load_cases())  # pyright: ignore[reportArgumentType]


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def client(
    exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Langfuse]:
    """A real client that keeps its spans in memory and never uses the network."""
    client = Langfuse(
        public_key=f"pk-lf-{uuid.uuid4()}",
        secret_key="sk-lf-test",
        base_url="http://localhost:9",
        span_exporter=exporter,
    )
    monkeypatch.setattr(client, "_get_project_id", lambda: "p1")
    monkeypatch.setattr(client, "create_score", lambda **kwargs: None)
    monkeypatch.setattr(
        experiment, "fetch_items", lambda _: [item(case) for case in load_cases()]
    )
    yield client
    client.shutdown()


def test_a_run_becomes_one_experiment_and_reports_what_is_missing(
    client: Langfuse,
    exporter: InMemorySpanExporter,
    cases: dict[str, EvaluationCase],
    capsys: pytest.CaptureFixture[str],
) -> None:
    chosen = [cases["fc-weather"], cases["fc-urgent-job"], cases["fc-too-vague"]]

    def ask(case: EvaluationCase) -> CaseRun:
        if case.id == "fc-too-vague":
            raise ConnectionError("no network")
        answer = None if case.id == "fc-urgent-job" else "I cannot know that."
        return CaseRun(answer, 2, 500, 50)

    result, runs = run_experiment(client, "try", chosen, ask, {"code": "abc1234"})
    print_results(chosen, runs)

    assert result.run_name.startswith("try-")
    passed: dict[Any, Any] = {
        r.output["case_id"]: r.evaluations[0].value for r in result.item_results
    }
    assert passed == {"fc-weather": True, "fc-urgent-job": False}
    ids = {
        str((span.attributes or {}).get("langfuse.experiment.id"))
        for span in exporter.get_finished_spans()
    }
    assert ids == {result.experiment_id}
    report = capsys.readouterr().out
    assert "Correct: 1 of 2 (by the rules alone: 1)" in report
    assert "Tokens per correct case: 1100" in report
    assert "NOT MEASURED: fc-too-vague" in report


def test_without_the_run_flag_nothing_is_asked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["experiment"])
    monkeypatch.setattr(experiment, "run_for_real", pytest.fail)

    experiment.main()

    assert "25 cases, 28 questions." in capsys.readouterr().out
