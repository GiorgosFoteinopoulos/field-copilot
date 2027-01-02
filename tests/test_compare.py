"""A change counts as a saving only when every line of the rule holds."""

import pytest

from field_copilot.compare import check_comparable, cost, print_comparison, verdict
from field_copilot.run_records import CaseRecord, RunRecord

MODEL = "claude-haiku-5-5"


def runs(
    name: str,
    tokens: list[int],
    *,
    output: int = 100,
    wrong: dict[str, int] | None = None,
    checks: str = "c1",
) -> list[RunRecord]:
    """One run per total. `wrong` says in how many of the runs a case fails."""
    wrong = wrong or {}

    def case(case_id: str, number: int, total: int) -> CaseRecord:
        return CaseRecord(
            correct=number >= wrong.get(case_id, 0),
            problems=[],
            answer="Answer",
            model_calls=2,
            input_tokens=total - output,
            output_tokens=output,
            tools=[],
        )

    return [
        RunRecord(
            name=name,
            run_name=f"{name}-{number}",
            code=f"code-{name}",
            model=MODEL,
            judge="j1",
            checks=checks,
            cases={
                "fc-a": case("fc-a", number, total),
                "fc-b": case("fc-b", number, 1000),
            },
        )
        for number, total in enumerate(tokens)
    ]


# One known weak case, so that the lowest old run has 1 of 2 correct.
OLD = runs("old", [5000, 5100, 5200], wrong={"fc-b": 1})


def test_the_cost_counts_output_at_its_own_price() -> None:
    # 5,800 input tokens at 0.10 and 200 output tokens at 0.50 dollars per million.
    assert cost(OLD[0]) == pytest.approx(0.00068)


@pytest.mark.parametrize(
    ("new", "expected"),
    [
        (runs("new", [4000, 4100, 4200]), "REAL SAVING"),
        # One of the three is as expensive as the cheapest old run.
        (runs("new", [4000, 4100, 5000]), "NOT PROVEN"),
        # Fewer tokens, but more of them are output, which costs five times more.
        (runs("new", [4900, 4900, 4900], output=900), "NOT PROVEN"),
        (runs("new", [4000, 4100, 4200], wrong={"fc-a": 1}), "READ FIRST"),
        (runs("new", [4000, 4100, 4200], wrong={"fc-a": 2}), "REJECTED"),
        # The weak case may stay weak, but no run may fall below the lowest old run.
        (runs("new", [4000, 4100, 4200], wrong={"fc-b": 3}), "REAL SAVING"),
        (runs("new", [4000, 4100, 4200], wrong={"fc-a": 1, "fc-b": 3}), "REJECTED"),
    ],
)
def test_the_verdict_follows_the_rule(new: list[RunRecord], expected: str) -> None:
    assert verdict(OLD, new).startswith(expected)


@pytest.mark.parametrize(
    ("new", "message"),
    [
        (runs("new", [4000, 4100]), "needs 3"),
        (runs("new", [4000, 4100, 4200], checks="c2"), "different text"),
    ],
)
def test_versions_that_cannot_be_compared_are_refused(
    new: list[RunRecord], message: str
) -> None:
    with pytest.raises(SystemExit, match=message):
        check_comparable(OLD, new)


def test_the_largest_saving_comes_first(capsys: pytest.CaptureFixture[str]) -> None:
    print_comparison(OLD, runs("new", [4000, 4100, 4200], wrong={"fc-b": 1}))

    lines = capsys.readouterr().out.splitlines()
    assert lines[4].split() == [
        *("fc-a", "3/3", ">", "3/3", "2", ">", "2"),
        *("5100", ">", "4100", "-20%"),
    ]
    assert lines[5].startswith("fc-b")
    assert "1. yes  every total is below 6000 tokens (highest: 5200)" in lines
    assert lines[-1].startswith("REAL SAVING")
