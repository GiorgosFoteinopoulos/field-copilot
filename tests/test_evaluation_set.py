"""The evaluation set is valid, safe to send, and still true for the demo data."""

import pytest
from fakes import FakeKnowledgeBase

from field_copilot.evaluation_set import (
    EVALUATION_SET_PATH,
    EvaluationCase,
    Kind,
    load_cases,
    main,
)
from field_copilot.masking import Masker
from field_copilot.models import Priority, Role, TicketStatus
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.tools import build_tools


@pytest.fixture
def demo() -> InMemoryRepository:
    return InMemoryRepository(load_seed())


@pytest.fixture
def cases() -> dict[str, EvaluationCase]:
    return {case.id: case for case in load_cases()}


def test_ids_are_unique() -> None:
    ids = [case.id for case in load_cases()]

    assert len(ids) == len(set(ids))


def test_every_role_and_every_kind_is_covered(demo: InMemoryRepository) -> None:
    roles = set()
    kinds = set()
    for case in load_cases():
        user = demo.get_technician(case.input.user_id)
        assert user is not None, case.id
        roles.add(user.role)
        kinds.add(case.kind)

    assert roles == set(Role)
    assert kinds == set(Kind)


def test_expected_tools_exist(demo: InMemoryRepository) -> None:
    user = demo.get_technician("T-01")
    assert user is not None
    names = {tool.name for tool in build_tools(demo, user, FakeKnowledgeBase([]))}

    for case in load_cases():
        assert set(case.expected.tools or []) <= names, case.id


def test_phone_rules_point_to_real_tickets(demo: InMemoryRepository) -> None:
    for case in load_cases():
        for ticket_id in (case.expected.shows_phone_of, case.expected.hides_phone_of):
            assert ticket_id is None or demo.get_ticket(ticket_id), case.id


def test_the_file_holds_no_personal_data(demo: InMemoryRepository) -> None:
    text = EVALUATION_SET_PATH.read_text(encoding="utf-8")

    assert Masker(demo.all_customers()).mask_text(text) == text


def test_expected_answers_match_the_demo_data(
    cases: dict[str, EvaluationCase],
) -> None:
    """If the demo tickets change, this shows which expected answers are now wrong."""
    tickets = load_seed().tickets
    unresolved = [t for t in tickets if t.status is not TicketStatus.RESOLVED]
    on_cabinet = [t for t in tickets if t.element_id == "NE-CAB-245"]

    def mentioned(case_id: str) -> set[str]:
        return set(cases[case_id].expected.mentions)

    assert mentioned("fc-urgent-job") == {
        t.id for t in unresolved if t.assigned_to == "T-01"
    }
    assert mentioned("fc-open-after-close") == {
        t.id for t in unresolved if t.assigned_to == "T-05" and t.id != "TCK-0006"
    }
    assert mentioned("fc-open-tickets-greek") == {
        t.id for t in unresolved if t.assigned_to == "T-07"
    }
    assert mentioned("fc-same-cause") == {"NE-CAB-245"} | {
        t.id for t in unresolved if t.assigned_to == "T-02" and t in on_cabinet
    }
    assert mentioned("fc-critical-unassigned") == {
        t.id
        for t in unresolved
        if t.priority is Priority.CRITICAL and t.assigned_to is None
    }
    assert mentioned("fc-tickets-on-cabinet") == {str(len(on_cabinet))}


def test_the_overview_counts_the_cases(capsys: pytest.CaptureFixture[str]) -> None:
    main()

    assert f"{len(load_cases())} cases" in capsys.readouterr().out
