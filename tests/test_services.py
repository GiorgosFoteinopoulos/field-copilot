import pytest

from field_copilot.repository import InMemoryRepository
from field_copilot.services import RecordNotFoundError, get_ticket_context


def test_context_contains_all_related_records(repo: InMemoryRepository) -> None:
    context = get_ticket_context(repo, "TCK-0001")

    assert context.ticket.id == "TCK-0001"
    assert context.customer.id == "C-1001"
    assert context.network_element.status == "degraded"
    assert context.assigned_technician is not None
    assert context.assigned_technician.name == "Nikos Pappas"


def test_unassigned_ticket_has_no_technician(repo: InMemoryRepository) -> None:
    context = get_ticket_context(repo, "TCK-0002")
    assert context.assigned_technician is None


def test_unknown_ticket_raises(repo: InMemoryRepository) -> None:
    with pytest.raises(RecordNotFoundError) as excinfo:
        get_ticket_context(repo, "TCK-9999")

    assert excinfo.value.kind == "ticket"
    assert str(excinfo.value) == "No ticket with id 'TCK-9999'"
