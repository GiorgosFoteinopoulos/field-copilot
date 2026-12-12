from field_copilot.models import Ticket, TicketStatus
from field_copilot.repository import FieldRepository, InMemoryRepository
from field_copilot.seed import SeedData


def make_ticket(ticket_id: str, priority: str, status: str, opened_at: str) -> Ticket:
    return Ticket.model_validate(
        {
            "id": ticket_id,
            "title": "Test ticket",
            "description": "Made for a test.",
            "priority": priority,
            "status": status,
            "customer_id": "C-1",
            "element_id": "NE-1",
            "assigned_to": "T-01",
            "opened_at": opened_at,
        }
    )


def test_in_memory_repository_satisfies_the_protocol(repo: InMemoryRepository) -> None:
    assert isinstance(repo, FieldRepository)


def test_get_ticket_returns_the_ticket(repo: InMemoryRepository) -> None:
    ticket = repo.get_ticket("TCK-0002")
    assert ticket is not None
    assert ticket.customer_id == "C-1002"


def test_get_ticket_returns_none_for_unknown_id(repo: InMemoryRepository) -> None:
    assert repo.get_ticket("TCK-9999") is None


def test_open_tickets_are_sorted_by_urgency_then_age() -> None:
    data = SeedData(
        technicians=[],
        customers=[],
        network_elements=[],
        tickets=[
            make_ticket("TCK-0001", "low", "open", "2026-12-01T09:00:00+02:00"),
            make_ticket("TCK-0002", "critical", "open", "2026-12-05T09:00:00+02:00"),
            make_ticket("TCK-0003", "critical", "open", "2026-12-02T09:00:00+02:00"),
            make_ticket("TCK-0004", "high", "resolved", "2026-12-01T09:00:00+02:00"),
        ],
    )
    repo = InMemoryRepository(data)

    ids = [t.id for t in repo.open_tickets()]

    assert ids == ["TCK-0003", "TCK-0002", "TCK-0001"]


def test_tickets_for_technician(repo: InMemoryRepository) -> None:
    ids = [t.id for t in repo.tickets_for_technician("T-01")]
    assert ids == ["TCK-0001"]


def test_technician_without_tickets_gets_empty_list(repo: InMemoryRepository) -> None:
    assert repo.tickets_for_technician("T-04") == []


def test_update_ticket_status_replaces_the_stored_ticket(
    repo: InMemoryRepository,
) -> None:
    before = repo.get_ticket("TCK-0002")
    assert before is not None

    after = repo.update_ticket_status("TCK-0002", TicketStatus.RESOLVED)

    assert after is not None
    assert after.status is TicketStatus.RESOLVED
    assert repo.get_ticket("TCK-0002") is after
    assert before.status is TicketStatus.OPEN


def test_update_unknown_ticket_returns_none(repo: InMemoryRepository) -> None:
    assert repo.update_ticket_status("TCK-9999", TicketStatus.RESOLVED) is None
