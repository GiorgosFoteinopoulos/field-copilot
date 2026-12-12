"""Role-based access: who may see which ticket, and which customer details."""

from dataclasses import dataclass

from field_copilot.models import Role, Technician, Ticket
from field_copilot.repository import FieldRepository
from field_copilot.services import TicketContext, get_ticket_context

HIDDEN = "[hidden]"


@dataclass(frozen=True)
class AccessPolicy:
    sees_all_tickets: bool
    hidden_customer_fields: frozenset[str]


POLICIES: dict[Role, AccessPolicy] = {
    Role.FIELD_TECHNICIAN: AccessPolicy(
        sees_all_tickets=False,
        hidden_customer_fields=frozenset(),
    ),
    Role.TEAM_LEAD: AccessPolicy(
        sees_all_tickets=True,
        hidden_customer_fields=frozenset({"phone", "address"}),
    ),
    Role.DISPATCHER: AccessPolicy(
        sees_all_tickets=True,
        hidden_customer_fields=frozenset(),
    ),
}


class AccessDeniedError(PermissionError):
    """Raised when a user asks for a ticket their role does not allow."""

    def __init__(self, user: Technician, ticket_id: str) -> None:
        super().__init__(f"{user.id} ({user.role}) may not view {ticket_id}")
        self.user_id = user.id
        self.ticket_id = ticket_id


def can_view_ticket(user: Technician, ticket: Ticket) -> bool:
    policy = POLICIES[user.role]
    return policy.sees_all_tickets or ticket.assigned_to == user.id


def redact(context: TicketContext, user: Technician) -> TicketContext:
    """Return a copy of the context with the fields this role may not see hidden."""
    hidden = POLICIES[user.role].hidden_customer_fields
    if not hidden:
        return context

    masked_customer = context.customer.model_copy(
        update={field: HIDDEN for field in hidden}
    )
    return context.model_copy(update={"customer": masked_customer})


def view_ticket(
    repo: FieldRepository, user: Technician, ticket_id: str
) -> TicketContext:
    """The only way the rest of the application should read a ticket for a user."""
    context = get_ticket_context(repo, ticket_id)
    if not can_view_ticket(user, context.ticket):
        raise AccessDeniedError(user, ticket_id)
    return redact(context, user)
