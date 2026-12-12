from field_copilot.access import AccessDeniedError, view_ticket
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed


def main() -> None:
    data = load_seed()
    repo = InMemoryRepository(data)

    print("Open tickets, most urgent first:")
    for ticket in repo.open_tickets():
        print(f"  {ticket.id} [{ticket.priority}] {ticket.title}")

    print()
    print("TCK-0001 as each user sees it:")
    for user in data.technicians:
        try:
            view = view_ticket(repo, user, "TCK-0001")
        except AccessDeniedError as error:
            print(f"  {user.name}: DENIED ({error})")
        else:
            customer = view.customer
            print(
                f"  {user.name}: {customer.name}, {customer.phone}, {customer.address}"
            )
