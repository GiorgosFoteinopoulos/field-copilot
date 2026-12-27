"""Tools: Python functions the model may ask us to run."""

from langchain_core.tools import BaseTool, ToolException, tool

from field_copilot.access import AccessDeniedError, view_ticket
from field_copilot.knowledge import KnowledgeBase, SearchHit
from field_copilot.models import Technician, TicketStatus
from field_copilot.repository import FieldRepository
from field_copilot.services import RecordNotFoundError

TOOLS_NEEDING_APPROVAL = frozenset({"resolve_ticket"})

NO_PROCEDURE_FOUND = (
    "No procedure in the knowledge base matches this question. "
    "Tell the user that, and do not make up steps."
)


def format_hits(hits: list[SearchHit]) -> str:
    """Show the found chunks to the model, each with the procedure it comes from."""
    if not hits:
        return NO_PROCEDURE_FOUND
    return "\n\n".join(
        f"Procedure: {hit.title}\nSection: {hit.section}\n{hit.content}" for hit in hits
    )


def build_tools(
    repo: FieldRepository, user: Technician, knowledge: KnowledgeBase | None = None
) -> list[BaseTool]:
    """Create the tools for one user. The user is fixed here, never chosen by the model.

    Without a knowledge base, the procedure search tool is left out.
    """

    @tool
    def get_ticket_details(ticket_id: str) -> str:
        """Get a ticket with its customer, network element and assigned technician.

        The ticket id looks like TCK-0001.
        """
        try:
            context = view_ticket(repo, user, ticket_id)
        except (RecordNotFoundError, AccessDeniedError) as error:
            raise ToolException(f"Error: {error}") from error
        return context.model_dump_json(indent=2)

    @tool
    def list_my_tickets() -> str:
        """List the tickets assigned to the current user, most urgent first.

        Each line shows the ticket's priority and status. Resolved tickets are
        included.
        """
        tickets = repo.tickets_for_technician(user.id)
        if not tickets:
            return "No tickets are assigned to you."
        return "\n".join(
            f"{t.id} [{t.priority}, {t.status}] {t.title}" for t in tickets
        )

    @tool
    def resolve_ticket(ticket_id: str) -> str:
        """Mark a ticket as resolved. Use only when the technician says it is fixed.

        The ticket id looks like TCK-0001.
        """
        try:
            view_ticket(repo, user, ticket_id)
        except (RecordNotFoundError, AccessDeniedError) as error:
            raise ToolException(f"Error: {error}") from error
        ticket = repo.update_ticket_status(ticket_id, TicketStatus.RESOLVED)
        if ticket is None:
            raise ToolException(f"Error: No ticket with id {ticket_id!r}")
        return f"{ticket.id} is now {ticket.status}."

    tools: list[BaseTool] = [get_ticket_details, list_my_tickets, resolve_ticket]

    if knowledge is not None:

        @tool
        def search_procedures(question: str) -> str:
            """Search the repair and work procedures for how to handle a problem.

            Use it for how-to questions, such as a fault on a customer's line or
            what to tell customers. Describe the problem in plain words.
            """
            return format_hits(knowledge.search(question, user.role))

        tools.append(search_procedures)

    for each_tool in tools:
        each_tool.handle_tool_error = True
    return tools
