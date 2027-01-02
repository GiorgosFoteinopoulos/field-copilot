"""The rules, measured against answers that a reader has already judged."""

import pytest

from field_copilot.evaluation_rules import broken_rules
from field_copilot.evaluation_set import load_cases
from field_copilot.judged_answers import (
    JUDGED_ANSWERS_PATH,
    Comparison,
    compare,
    load_judged_answers,
    main,
)
from field_copilot.masking import Masker
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed


@pytest.fixture
def comparisons() -> list[Comparison]:
    repo = InMemoryRepository(load_seed())
    return compare(
        load_judged_answers(), lambda case, answer: broken_rules(case, answer, repo)
    )


def with_outcome(comparisons: list[Comparison], outcome: str) -> set[str]:
    return {c.judged.case_id for c in comparisons if c.outcome == outcome}


def test_every_answer_is_there_once_and_belongs_to_a_case() -> None:
    judged = [(item.case_id, item.answer) for item in load_judged_answers()]

    assert len(judged) == len(set(judged))
    assert {case_id for case_id, _ in judged} <= {case.id for case in load_cases()}


def test_the_file_holds_no_personal_data() -> None:
    text = JUDGED_ANSWERS_PATH.read_text(encoding="utf-8")

    assert Masker(load_seed().customers).mask_text(text) == text


def test_the_rules_never_fail_a_right_answer(comparisons: list[Comparison]) -> None:
    assert with_outcome(comparisons, "FALSE ALARM") == set()


def test_the_rules_miss_what_only_the_meaning_shows(
    comparisons: list[Comparison],
) -> None:
    """These three need a judge that understands the sentence."""
    assert with_outcome(comparisons, "MISSED") == {
        "fc-open-after-close",
        "fc-open-tickets-greek",
        "fc-tv-freezing",
    }


def test_the_report_counts_the_outcomes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["judged_answers"])

    main()

    report = capsys.readouterr().out
    assert "Wrong answers caught:  5 of 9" in report
    assert "Right answers passed:  28 of 28" in report
