"""Tools: Python functions the model may ask us to run."""

from langchain_core.tools import BaseTool, tool

from field_copilot.access import AccessDeniedError, view_ticket
from field_copilot.models import Technician
from field_copilot.repository import FieldRepository
from field_copilot.services import RecordNotFoundError


def build_tools(repo: FieldRepository, user: Technician) -> list[BaseTool]:
    """Create the tools for one user. The user is fixed here, never chosen by the model."""

    @tool
    def get_ticket_details(ticket_id: str) -> str:
        """Get a ticket with its customer, network element and assigned technician.
        The ticket id looks like TCK-0001."""

        try:
            context = view_ticket(repo, user, ticket_id)
        except (RecordNotFoundError, AccessDeniedError) as error:
            return f"Error: {error}"
        return context.model_dump_json(indent=2)

    @tool
    def list_my_tickets() -> str:
        """List the tickets assigned to the current user, most urgent first."""
        tickets = repo.tickets_for_technician(user.id)
        if not tickets:
            return "No tickets are assigned to you."
        return "\n".join(f"{t.id} [{t.priority}] {t.title}" for t in tickets)

    return [get_ticket_details, list_my_tickets]
