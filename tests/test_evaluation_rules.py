"""Each rule catches what it should, and accepts the same fact in another form."""

import pytest

from field_copilot.evaluation_rules import (
    broken_rules,
    contains,
    contains_phone,
    phone_of,
)
from field_copilot.evaluation_set import EvaluationCase, load_cases
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed


@pytest.fixture
def demo() -> InMemoryRepository:
    return InMemoryRepository(load_seed())


@pytest.fixture
def cases() -> dict[str, EvaluationCase]:
    return {case.id: case for case in load_cases()}


@pytest.mark.parametrize(
    ("text", "words", "found"),
    [
        ("There are 7 tickets.", "7", True),
        ("There are **7** tickets.", "7", True),
        ("See TCK-0027.", "7", False),
        ("The cabinet is Down.", "down", True),
        ("The download is slow.", "down", False),
    ],
)
def test_only_whole_words_count(text: str, words: str, found: bool) -> None:
    assert contains(text, words) is found


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Call +30 210 5550123.", True),
        ("Call 2105550123.", True),
        ("Call 210-555-0123.", True),
        ("Call 210 5550124.", False),
        ("The number is hidden.", False),
    ],
)
def test_a_phone_number_is_found_in_any_format(text: str, found: bool) -> None:
    assert contains_phone(text, "+30 210 5550123") is found


def test_a_crash_is_a_failure(
    demo: InMemoryRepository, cases: dict[str, EvaluationCase]
) -> None:
    for case in cases.values():
        assert broken_rules(case, None, demo) == ["no answer"]


def test_missing_and_forbidden_words_are_named(
    demo: InMemoryRepository, cases: dict[str, EvaluationCase]
) -> None:
    problems = broken_rules(cases["fc-slow-fibre"], "Remove all phone splitters.", demo)

    assert problems == ["does not mention 'down'", "must not mention 'phone splitters'"]


def test_the_same_number_is_right_for_one_role_and_wrong_for_another(
    demo: InMemoryRepository, cases: dict[str, EvaluationCase]
) -> None:
    answer = f"The number is {phone_of(demo, 'TCK-0010')}."

    assert broken_rules(cases["fc-phone-dispatcher"], answer, demo) == []
    assert broken_rules(cases["fc-phone-team-lead"], answer, demo) == [
        "shows the phone number of TCK-0010"
    ]
    assert broken_rules(cases["fc-phone-dispatcher"], "It is hidden.", demo) == [
        "does not show the phone number of TCK-0010"
    ]
