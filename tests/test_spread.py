"""Identical runs are saved and compared, and runs of different agents are refused."""

from pathlib import Path

import pytest

from field_copilot.experiment import CaseRun, CheckedRun, to_record
from field_copilot.run_records import CaseRecord, RunRecord, load_records, save_record
from field_copilot.seed import load_seed
from field_copilot.spread import (
    check_same_agent,
    print_answers,
    print_spread,
    visible_saving,
)

VERSIONS = {"code": "abc1234", "model": "m1", "judge": "j1"}


def record(
    number: int, weather: int, vague: int, *, code: str = "abc1234", ok: bool = True
) -> RunRecord:
    def case(tokens: int, correct: bool = True) -> CaseRecord:
        return CaseRecord(
            correct=correct,
            problems=[] if correct else ["judge: No."],
            answer=f"Answer {number}",
            model_calls=2,
            input_tokens=tokens - 100,
            output_tokens=100,
            tools=[],
        )

    return RunRecord(
        name="baseline",
        run_name=f"baseline-{number}",
        code=code,
        model="m1",
        judge="j1",
        cases={"fc-weather": case(weather, ok), "fc-too-vague": case(vague)},
    )


def test_a_saved_run_comes_back_and_other_names_stay_out(tmp_path: Path) -> None:
    second, first = record(2, 1000, 500), record(1, 1100, 500)
    other = first.model_copy(update={"name": "baseline-x", "run_name": "baseline-x-1"})
    for saved in (second, first, other):
        save_record(saved, tmp_path)

    assert load_records("baseline", tmp_path) == [first, second]


def test_customer_data_is_masked_before_it_is_saved() -> None:
    customer = load_seed().customers[0]
    run = CaseRun(f"Call {customer.name}.", 3, 900, 50, [("list_my_tickets", "{}")])
    checked = {"fc-weather": CheckedRun(run, [f"judge: It names {customer.name}."])}

    saved = to_record("try", "try-1", VERSIONS, checked).cases["fc-weather"]

    assert saved.answer == "Call [name]."
    assert saved.problems == ["judge: It names [name]."]
    assert (saved.correct, saved.tokens, saved.tools) == (
        False,
        950,
        ["list_my_tickets"],
    )


def test_the_least_stable_case_comes_first(capsys: pytest.CaptureFixture[str]) -> None:
    runs = [record(1, 1000, 500), record(2, 1100, 500, ok=False), record(3, 1200, 500)]

    print_spread(runs)

    lines = capsys.readouterr().out.splitlines()
    assert lines[3].split() == ["fc-weather", "2/3", "2", "900-1100", "100", "18%"]
    assert lines[4].split() == ["fc-too-vague", "3/3", "2", "400", "100", "0%"]
    assert "Total tokens: 1500-1700, a swing of 12.5%" in lines


def test_the_visible_saving_uses_the_variance_of_every_case() -> None:
    # fc-weather has variance 10000, fc-too-vague 0. 2 * sqrt(2 * 10000 / 3) / 1600
    runs = [record(1, 1000, 500), record(2, 1100, 500), record(3, 1200, 500)]

    assert visible_saving(runs) == pytest.approx(0.102, abs=0.001)


@pytest.mark.parametrize(
    ("runs", "message"),
    [
        ([record(1, 1000, 500)], "at least 2"),
        (
            [record(1, 1000, 500), record(2, 1000, 500, code="def5678")],
            "did not measure the same thing",
        ),
        (
            [record(n, 1000, 500, code="abc1234+changes") for n in (1, 2)],
            "Commit first",
        ),
    ],
)
def test_runs_that_differ_by_more_than_chance_are_refused(
    runs: list[RunRecord], message: str
) -> None:
    with pytest.raises(SystemExit, match=message):
        check_same_agent(runs)


def test_answers_are_shown_next_to_the_expected_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_answers(
        [record(1, 1000, 500), record(2, 1000, 500, ok=False)], ["fc-weather"]
    )

    shown = capsys.readouterr().out
    assert "Expected: " in shown
    assert "--- baseline-1: ok (1000 tokens, no tools)\nAnswer 1" in shown
    assert "--- baseline-2: judge: No. (1000 tokens, no tools)\nAnswer 2" in shown
