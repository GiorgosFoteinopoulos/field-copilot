"""Business operations built on top of the repository."""

from field_copilot.models import (
    Customer,
    FrozenModel,
    NetworkElement,
    Technician,
    Ticket,
)
from field_copilot.repository import FieldRepository


class RecordNotFoundError(LookupError):
    """Raised when a record that must exist cannot be found."""

    def __init__(self, kind: str, record_id: str) -> None:
        super().__init__(f"No {kind} with id {record_id!r}")
        self.kind = kind
        self.record_id = record_id


class TicketContext(FrozenModel):
    """Everything a technician needs to know about one ticket, in one object."""

    ticket: Ticket
    customer: Customer
    network_element: NetworkElement
    assigned_technician: Technician | None


def get_ticket_context(repo: FieldRepository, ticket_id: str) -> TicketContext:
    ticket = repo.get_ticket(ticket_id)
    if ticket is None:
        raise RecordNotFoundError("ticket", ticket_id)

    customer = repo.get_customer(ticket.customer_id)
    if customer is None:
        raise RecordNotFoundError("customer", ticket.customer_id)

    element = repo.get_network_element(ticket.element_id)
    if element is None:
        raise RecordNotFoundError("network element", ticket.element_id)

    technician = repo.get_technician(ticket.assigned_to) if ticket.assigned_to else None

    return TicketContext(
        ticket=ticket,
        customer=customer,
        network_element=element,
        assigned_technician=technician,
    )
