"""Old traces are found and deleted, and nothing is deleted by accident."""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from langfuse.api import AccessDeniedError
from langfuse.api.commons.types.observation_v2 import ObservationV2
from langfuse.api.observations.types.observations_v2meta import ObservationsV2Meta
from langfuse.api.observations.types.observations_v2response import (
    ObservationsV2Response,
)

from field_copilot import trace_cleanup
from field_copilot.trace_cleanup import delete_traces, find_traces, parse_arguments

START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
CUTOFF = START + timedelta(days=1)


def step(trace_id: str, minutes: int) -> ObservationV2:
    """One step of a trace, as Langfuse's API returns it."""
    return ObservationV2(
        id=f"{trace_id}-{minutes}",
        trace_id=trace_id,
        start_time=START + timedelta(minutes=minutes),
        project_id="p1",
        type="SPAN",
    )


@pytest.fixture
def client() -> MagicMock:
    """A Langfuse client whose project holds two old traces, on two pages."""
    fake = MagicMock()
    fake.api.observations.get_many.side_effect = [
        ObservationsV2Response(
            data=[step("newer", 30), step("older", 5)],
            meta=ObservationsV2Meta(cursor="page-2"),
        ),
        ObservationsV2Response(data=[step("older", 0)], meta=ObservationsV2Meta()),
    ]
    return fake


def test_each_trace_is_found_once_oldest_first(client: MagicMock) -> None:
    traces = find_traces(client, CUTOFF, environment="docker")

    assert list(traces) == ["older", "newer"]
    assert traces["older"] == START
    for call in client.api.observations.get_many.call_args_list:
        assert call.kwargs["to_start_time"] == CUTOFF
        assert call.kwargs["environment"] == "docker"


def test_traces_are_deleted_in_batches() -> None:
    client = MagicMock()

    delete_traces(client, [f"t{i}" for i in range(2500)])

    calls = client.api.trace.delete_multiple.call_args_list
    assert [len(call.kwargs["trace_ids"]) for call in calls] == [1000, 1000, 500]


@pytest.mark.parametrize(("extra", "deletions"), [([], 0), (["--delete"], 1)])
def test_only_the_delete_flag_deletes(
    client: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    deletions: int,
) -> None:
    monkeypatch.setattr("sys.argv", ["trace_cleanup", "--days", "14", *extra])
    monkeypatch.setattr(trace_cleanup, "create_api_client", lambda: client)

    trace_cleanup.main()

    assert client.api.trace.delete_multiple.call_count == deletions


def test_a_key_that_may_not_delete_gets_a_clear_message(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    client.api.trace.delete_multiple.side_effect = AccessDeniedError(body={})
    monkeypatch.setattr("sys.argv", ["trace_cleanup", "--days", "14", "--delete"])
    monkeypatch.setattr(trace_cleanup, "create_api_client", lambda: client)

    with pytest.raises(SystemExit, match="traces:delete"):
        trace_cleanup.main()


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--days", "0"],
        ["--before", "yesterday"],
        ["--days", "1", "--before", "2026-12-26 14:05"],
    ],
)
def test_unclear_arguments_are_rejected(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_arguments(arguments)
