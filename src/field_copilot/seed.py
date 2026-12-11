"""Loading the sample dataset that stands in for real company systems."""

from pathlib import Path

from pydantic import BaseModel

from field_copilot.models import Customer, NetworkElement, Technician, Ticket

DEFAULT_SEED_PATH = Path(__file__).resolve().parent / "data" / "seed.json"


class SeedData(BaseModel):
    technicians: list[Technician]
    customers: list[Customer]
    network_elements: list[NetworkElement]
    tickets: list[Ticket]


def load_seed(path: Path = DEFAULT_SEED_PATH) -> SeedData:
    """Read the JSON file and validate every record against the domain models."""
    raw_json = path.read_text(encoding="utf-8")
    return SeedData.model_validate_json(raw_json)
