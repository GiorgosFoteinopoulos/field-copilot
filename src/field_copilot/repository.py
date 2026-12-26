"""Data access: one interface, with replaceable implementations behind it."""

from datetime import datetime
from typing import Protocol, runtime_checkable

from field_copilot.models import (
    Customer,
    NetworkElement,
    Priority,
    Technician,
    Ticket,
    TicketStatus,
)
from field_copilot.seed import SeedData

PRIORITY_RANK: dict[Priority, int] = {
    Priority.CRITICAL: 0,
    Priority.HIGH: 1,
    Priority.MEDIUM: 2,
    Priority.LOW: 3,
}


def urgency_key(ticket: Ticket) -> tuple[int, datetime]:
    """Sort key: most urgent priority first, then the oldest ticket first."""
    return PRIORITY_RANK[ticket.priority], ticket.opened_at


@runtime_checkable
class FieldRepository(Protocol):
    """Everything the rest of the application may ask the data layer."""

    def get_ticket(self, ticket_id: str) -> Ticket | None: ...

    def get_customer(self, customer_id: str) -> Customer | None: ...

    def all_customers(self) -> list[Customer]: ...

    def get_network_element(self, element_id: str) -> NetworkElement | None: ...

    def get_technician(self, technician_id: str) -> Technician | None: ...

    def tickets_for_technician(self, technician_id: str) -> list[Ticket]: ...

    def open_tickets(self) -> list[Ticket]: ...

    def update_ticket_status(
        self, ticket_id: str, status: TicketStatus
    ) -> Ticket | None: ...


class InMemoryRepository:
    """A FieldRepository that keeps everything in dicts, loaded from SeedData."""

    def __init__(self, data: SeedData) -> None:
        self._tickets = {t.id: t for t in data.tickets}
        self._customers = {c.id: c for c in data.customers}
        self._elements = {e.id: e for e in data.network_elements}
        self._technicians = {t.id: t for t in data.technicians}

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        return self._tickets.get(ticket_id)

    def get_customer(self, customer_id: str) -> Customer | None:
        return self._customers.get(customer_id)

    def all_customers(self) -> list[Customer]:
        return list(self._customers.values())

    def get_network_element(self, element_id: str) -> NetworkElement | None:
        return self._elements.get(element_id)

    def get_technician(self, technician_id: str) -> Technician | None:
        return self._technicians.get(technician_id)

    def tickets_for_technician(self, technician_id: str) -> list[Ticket]:
        mine = [t for t in self._tickets.values() if t.assigned_to == technician_id]
        return sorted(mine, key=urgency_key)

    def open_tickets(self) -> list[Ticket]:
        unresolved = [
            t for t in self._tickets.values() if t.status is not TicketStatus.RESOLVED
        ]
        return sorted(unresolved, key=urgency_key)

    def update_ticket_status(
        self, ticket_id: str, status: TicketStatus
    ) -> Ticket | None:
        ticket = self._tickets.get(ticket_id)
        if ticket is None:
            return None
        updated = ticket.model_copy(update={"status": status})
        self._tickets[ticket_id] = updated
        return updated
