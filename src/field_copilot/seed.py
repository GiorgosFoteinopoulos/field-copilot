"""Loading the sample dataset that stands in for real company systems."""

from pathlib import Path

from pydantic import BaseModel

from field_copilot.models import Customer, NetworkElement, Technician, Ticket

DEMO_DATA_PATH = Path(__file__).resolve().parent / "data" / "seed.json"


class SeedData(BaseModel):
    technicians: list[Technician]
    customers: list[Customer]
    network_elements: list[NetworkElement]
    tickets: list[Ticket]


def load_seed(path: Path = DEMO_DATA_PATH) -> SeedData:
    """Read the JSON file and validate every record against the domain models."""
    raw_json = path.read_text(encoding="utf-8")
    return SeedData.model_validate_json(raw_json)


def find_broken_references(data: SeedData) -> list[str]:
    """List every ticket field that points to a record that does not exist."""
    customer_ids = {c.id for c in data.customers}
    element_ids = {e.id for e in data.network_elements}
    technician_ids = {t.id for t in data.technicians}

    problems: list[str] = []
    for ticket in data.tickets:
        if ticket.customer_id not in customer_ids:
            problems.append(f"{ticket.id}: unknown customer {ticket.customer_id}")
        if ticket.element_id not in element_ids:
            problems.append(f"{ticket.id}: unknown network element {ticket.element_id}")
        if ticket.assigned_to is not None and ticket.assigned_to not in technician_ids:
            problems.append(f"{ticket.id}: unknown technician {ticket.assigned_to}")
    return problems
