import pytest

from field_copilot.access import (
    HIDDEN,
    POLICIES,
    AccessDeniedError,
    can_view_ticket,
    view_ticket,
)
from field_copilot.models import Role, Technician
from field_copilot.repository import InMemoryRepository


def get_user(repo: InMemoryRepository, user_id: str) -> Technician:
    user = repo.get_technician(user_id)
    assert user is not None
    return user


def test_every_role_has_a_policy() -> None:
    assert set(POLICIES) == set(Role)


@pytest.mark.parametrize(
    ("user_id", "ticket_id", "allowed"),
    [
        ("T-01", "TCK-0001", True),
        ("T-01", "TCK-0003", False),
        ("T-01", "TCK-0002", False),
        ("T-03", "TCK-0003", True),
        ("T-04", "TCK-0002", True),
    ],
)
def test_who_can_view_which_ticket(
    repo: InMemoryRepository, user_id: str, ticket_id: str, allowed: bool
) -> None:
    user = get_user(repo, user_id)
    ticket = repo.get_ticket(ticket_id)
    assert ticket is not None

    assert can_view_ticket(user, ticket) is allowed


@pytest.mark.parametrize(
    ("user_id", "contact_visible"),
    [
        ("T-01", True),
        ("T-03", False),
        ("T-04", True),
    ],
)
def test_customer_contact_visibility_by_role(
    repo: InMemoryRepository, user_id: str, contact_visible: bool
) -> None:
    view = view_ticket(repo, get_user(repo, user_id), "TCK-0001")

    assert view.customer.name == "Maria Konstantinou"
    assert (view.customer.phone != HIDDEN) is contact_visible
    assert (view.customer.address != HIDDEN) is contact_visible


def test_viewing_someone_elses_ticket_raises(repo: InMemoryRepository) -> None:
    with pytest.raises(AccessDeniedError):
        view_ticket(repo, get_user(repo, "T-01"), "TCK-0003")


def test_redaction_does_not_change_the_stored_data(repo: InMemoryRepository) -> None:
    view_ticket(repo, get_user(repo, "T-03"), "TCK-0001")

    stored = repo.get_customer("C-1001")
    assert stored is not None
    assert stored.phone == "+30 690 000 0001"
