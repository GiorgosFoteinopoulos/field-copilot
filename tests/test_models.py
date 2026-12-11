from datetime import datetime

import pytest
from pydantic import ValidationError

from field_copilot.models import Priority, Role, Technician, Ticket, TicketStatus
from field_copilot.seed import SeedData

VALID_TICKET = {
    "id": "TCK-0099",
    "title": "Router keeps rebooting",
    "description": "Reboots every ten minutes.",
    "priority": "low",
    "customer_id": "C-1001",
    "element_id": "NE-OLT-07",
    "opened_at": "2026-12-11T09:00:00+02:00",
}


def test_seed_loads_all_records(seed: SeedData) -> None:
    assert len(seed.technicians) == 4
    assert len(seed.tickets) == 3


def test_strings_are_converted_to_proper_types() -> None:
    ticket = Ticket.model_validate(VALID_TICKET)
    assert ticket.priority is Priority.LOW
    assert isinstance(ticket.opened_at, datetime)
    assert ticket.status is TicketStatus.OPEN
    assert ticket.assigned_to is None


def test_invalid_ticket_id_is_rejected() -> None:
    bad = VALID_TICKET | {"id": "12345"}
    with pytest.raises(ValidationError):
        Ticket.model_validate(bad)


def test_unknown_role_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Technician(id="T-99", name="Test", role="manager", region="Attica")


def test_unknown_field_is_rejected() -> None:
    bad = VALID_TICKET | {"colour": "red"}
    with pytest.raises(ValidationError):
        Ticket.model_validate(bad)


def test_models_are_immutable(seed: SeedData) -> None:
    ticket = seed.tickets[0]
    with pytest.raises(ValidationError):
        ticket.priority = Priority.LOW


def test_role_behaves_like_a_string() -> None:
    assert Role.TEAM_LEAD == "team_lead"


def test_every_ticket_points_to_existing_records(seed: SeedData) -> None:
    customer_ids = {c.id for c in seed.customers}
    element_ids = {e.id for e in seed.network_elements}
    technician_ids = {t.id for t in seed.technicians}

    for ticket in seed.tickets:
        assert ticket.customer_id in customer_ids
        assert ticket.element_id in element_ids
        if ticket.assigned_to is not None:
            assert ticket.assigned_to in technician_ids
