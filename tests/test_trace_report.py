from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from langfuse.api.commons.types.observation_v2 import ObservationV2
from langfuse.api.observations.types.observations_v2meta import ObservationsV2Meta
from langfuse.api.observations.types.observations_v2response import (
    ObservationsV2Response,
)

from field_copilot.token_usage import TokenUsage
from field_copilot.trace_report import (
    fetch_observations,
    percentile,
    print_report,
    print_totals,
    summarise,
)

START = datetime(2026, 12, 17, 20, 0, tzinfo=UTC)


def step(trace_id: str, type_: str, name: str, **fields: Any) -> ObservationV2:
    """One observation, as Langfuse's API returns it."""
    return ObservationV2(
        id=f"{trace_id}-{name}-{fields.get('input', '')}",
        trace_id=trace_id,
        start_time=fields.pop("start_time", START),
        project_id="p1",
        type=type_,
        name=name,
        **fields,
    )


def generation(trace_id: str, input_tokens: int = 100) -> ObservationV2:
    return step(
        trace_id,
        "GENERATION",
        "ChatAnthropic",
        usage_details={"input": input_tokens, "output": 10},
        total_cost=0.0001,
        input=str(input_tokens),
    )


def a_normal_ticket_question(trace_id: str) -> list[ObservationV2]:
    return [
        step(trace_id, "CHAIN", "LangGraph", is_root_observation=True, latency=2.5),
        generation(trace_id, 200),
        step(trace_id, "TOOL", "get_ticket_details", input='{"ticket_id": "1"}'),
        generation(trace_id, 300),
    ]


def test_a_normal_question_is_summarised_without_problems() -> None:
    [summary] = summarise(a_normal_ticket_question("t1"))

    assert summary.first_tool == "get_ticket_details"
    assert summary.model_calls == 2
    assert summary.tokens == TokenUsage(fresh_input=500, output=20)
    assert summary.seconds == 2.5
    assert summary.problems == []


def test_more_model_calls_than_the_budget_is_flagged() -> None:
    steps = [*a_normal_ticket_question("t1"), generation("t1", 400)]

    [summary] = summarise(steps)

    assert summary.problems == ["3 model calls (budget 2)"]


def test_the_first_tool_is_the_earliest_one_whatever_the_order_of_the_api() -> None:
    later = START + timedelta(seconds=5)
    steps = [
        step("t1", "TOOL", "get_ticket_details", start_time=later),
        step("t1", "TOOL", "list_my_tickets"),
    ]

    [summary] = summarise(steps)
    [no_tools] = summarise([generation("t2")])

    assert summary.first_tool == "list_my_tickets"
    assert no_tools.first_tool == "-"


def test_the_same_tool_with_the_same_input_twice_is_flagged() -> None:
    again = step("t1", "TOOL", "get_ticket_details", input='{"ticket_id": "1"}')
    other = step("t1", "TOOL", "get_ticket_details", input='{"ticket_id": "2"}')

    [summary] = summarise([*a_normal_ticket_question("t1"), again, other])

    assert summary.repeated_tools == ["get_ticket_details"]


def test_an_expected_tool_failure_is_counted_but_is_not_a_problem() -> None:
    failed = step("t1", "TOOL", "get_ticket_details", level="ERROR", input="x")

    [summary] = summarise([*a_normal_ticket_question("t1"), failed])

    assert summary.tool_errors == 1
    assert summary.problems == []


def test_a_crash_is_one_problem_however_many_steps_it_passed_through() -> None:
    steps = [
        step("t1", "CHAIN", "LangGraph", is_root_observation=True, level="ERROR"),
        step("t1", "CHAIN", "tools", level="ERROR"),
        step("t1", "TOOL", "get_ticket_details", level="ERROR"),
    ]

    [summary] = summarise(steps)

    assert summary.problems == ["crashed"]


def test_an_error_that_did_not_reach_the_root_is_still_shown() -> None:
    failed = step("t1", "CHAIN", "model", level="ERROR")

    [summary] = summarise([*a_normal_ticket_question("t1"), failed])

    assert summary.problems == ["1 step error(s)"]


def test_percentiles_are_real_values_from_the_list() -> None:
    values = list(range(20, 0, -1))  # 20 down to 1: the order must not matter

    assert percentile(values, 50) == 10
    assert percentile(values, 95) == 19
    assert percentile([7], 95) == 7


def test_the_totals_leave_out_traces_without_tokens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    usage = {"input": 100, "cache_read_input_tokens": 300}
    real = step("t1", "GENERATION", "answer-question", usage_details=usage)
    scripted = step("t2", "GENERATION", "ScriptedModel")

    print_totals(summarise([real, scripted]))

    printed = capsys.readouterr().out
    assert "from 1 traces with tokens" in printed
    assert "in tok         400       400" in printed
    assert "Input read from the cache: 75.0%" in printed


def test_traces_are_kept_apart_and_newest_first() -> None:
    later = START + timedelta(minutes=5)
    newer = [step("t2", "CHAIN", "LangGraph", start_time=later)]

    summaries = summarise([*a_normal_ticket_question("t1"), *newer])

    assert [s.trace_id for s in summaries] == ["t2", "t1"]


def test_the_report_shows_cached_tokens_and_warns_about_unknown_kinds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    usage = {"input": 100, "cache_read_input_tokens": 1400, "input_audio": 7}
    cached = step("t1", "GENERATION", "answer-question", usage_details=usage)

    print_report(summarise([cached]))

    printed = capsys.readouterr().out
    assert "   1500    1400       0       0" in printed
    assert "does not count yet:\n  input_audio" in printed


def test_every_page_is_fetched() -> None:
    client = MagicMock()
    client.api.observations.get_many.side_effect = [
        ObservationsV2Response(
            data=a_normal_ticket_question("t1")[:2],
            meta=ObservationsV2Meta(cursor="page-2"),
        ),
        ObservationsV2Response(
            data=a_normal_ticket_question("t1")[2:], meta=ObservationsV2Meta()
        ),
    ]

    observations = fetch_observations(client, START, environment=None)

    assert len(observations) == 4
    second_call = client.api.observations.get_many.call_args_list[1]
    assert second_call.kwargs["cursor"] == "page-2"
