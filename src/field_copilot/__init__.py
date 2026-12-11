from field_copilot.seed import load_seed


def main() -> None:
    data = load_seed()
    print(
        f"Loaded {len(data.technicians)} technicians, "
        f"{len(data.customers)} customers, "
        f"{len(data.network_elements)} network elements, "
        f"{len(data.tickets)} tickets."
    )
    for ticket in data.tickets:
        print(f"  {ticket.id} [{ticket.priority}] {ticket.title}")
