from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.services import get_ticket_context


def main() -> None:
    repo = InMemoryRepository(load_seed())

    print("Open tickets, most urgent first:")
    for ticket in repo.open_tickets():
        print(f"  {ticket.id} [{ticket.priority}] {ticket.title}")

    context = get_ticket_context(repo, "TCK-0001")
    technician = context.assigned_technician
    print()
    print(f"Ticket {context.ticket.id}: {context.ticket.title}")
    print(f"  Customer: {context.customer.name}, {context.customer.address}")
    print(
        f"  Network element: {context.network_element.id} "
        f"({context.network_element.kind}) is {context.network_element.status}"
    )
    print(f"  Assigned to: {technician.name if technician else 'nobody yet'}")
