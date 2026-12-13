"""Generate the demo dataset: a fictional but realistic set of staff, customers,
network elements and tickets. Run with: uv run python -m field_copilot.demo_data
"""

import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from field_copilot.seed import DEMO_DATA_PATH, SeedData

ATHENS = timezone(timedelta(hours=2))
NOW = datetime(2026, 12, 13, 9, 0, tzinfo=ATHENS)
RANDOM_SEED = 42
CUSTOMER_COUNT = 40
TICKET_COUNT = 36

STAFF = [
    ("T-01", "Nikos Pappas", "field_technician", "Attica North"),
    ("T-02", "Eleni Georgiou", "field_technician", "Attica South"),
    ("T-03", "Kostas Dimou", "team_lead", "Attica North"),
    ("T-04", "Anna Petrou", "dispatcher", "Attica"),
    ("T-05", "Dimitris Vlachos", "field_technician", "Attica North"),
    ("T-06", "Sofia Karali", "field_technician", "Attica South"),
    ("T-07", "Petros Antoniou", "field_technician", "Piraeus"),
    ("T-08", "Ioanna Mavridi", "field_technician", "Piraeus"),
    ("T-09", "Vasso Nikolaou", "team_lead", "Attica South"),
]


@dataclass(frozen=True)
class Area:
    region: str
    streets: tuple[str, ...]


AREAS = [
    Area(
        "Attica North",
        ("Kifisias", "Vas. Sofias", "Agiou Konstantinou", "Kapodistriou"),
    ),
    Area(
        "Attica South", ("Poseidonos", "Vouliagmenis", "Lazaraki", "Grigoriou Lambraki")
    ),
    Area(
        "Piraeus",
        ("Akti Miaouli", "Iroon Polytechniou", "Grigoriou Lambraki", "Karaiskou"),
    ),
]

ELEMENTS = [
    ("NE-OLT-07", "OLT", "Marousi exchange", "degraded", "Attica North"),
    ("NE-OLT-11", "OLT", "Kifisia exchange", "up", "Attica North"),
    ("NE-CAB-112", "street cabinet", "Chalandri centre", "up", "Attica North"),
    ("NE-CAB-245", "street cabinet", "Glyfada centre", "down", "Attica South"),
    ("NE-OLT-21", "OLT", "Voula exchange", "up", "Attica South"),
    ("NE-CAB-301", "street cabinet", "Piraeus port", "degraded", "Piraeus"),
    ("NE-OLT-31", "OLT", "Piraeus exchange", "up", "Piraeus"),
]

FIRST_NAMES = (
    "Maria",
    "Giannis",
    "Katerina",
    "Giorgos",
    "Eleni",
    "Christos",
    "Despina",
    "Panagiotis",
    "Athina",
    "Stelios",
    "Fotini",
    "Michalis",
    "Zoe",
    "Thanos",
)

LAST_NAMES = (
    "Konstantinou",
    "Alexiou",
    "Papadopoulou",
    "Ioannou",
    "Stavrou",
    "Raptis",
    "Christodoulou",
    "Makri",
    "Sarris",
    "Lemonidou",
    "Theodorou",
    "Kyriakou",
)

BUSINESS_NAMES = (
    "Alpha Bakery",
    "Blue Harbour Cafe",
    "Delta Pharmacy",
    "Olive Tree Taverna",
    "Kronos Accounting",
    "Aegean Dental Clinic",
    "Hermes Logistics",
)
HOME_PLANS = ("Fiber 300", "Fiber 500", "VDSL 100", "VDSL 50")
BUSINESS_PLANS = ("Business Fiber 1000", "Business Fiber 500")

FAULTS = [
    (
        "No internet connection",
        "Router shows a red LOS light; no service since {time}.",
    ),
    ("Very slow speeds", "Speed tests show {speed} Mbps instead of the plan speed."),
    (
        "Connection drops repeatedly",
        "Line drops every few minutes, worst in the evening.",
    ),
    ("No dial tone on the landline", "Phone line is silent; internet still works."),
    ("TV service freezing", "IPTV picture freezes several times an hour."),
    (
        "Router keeps rebooting",
        "Router restarts by itself roughly every {minutes} minutes.",
    ),
]


def make_technicians() -> list[dict[str, str]]:
    return [
        {"id": tid, "name": name, "role": role, "region": region}
        for tid, name, role, region in STAFF
    ]


def make_elements() -> list[dict[str, str]]:
    return [
        {"id": eid, "kind": kind, "location": location, "status": status}
        for eid, kind, location, status, _region in ELEMENTS
    ]


def make_customers(rng: random.Random) -> list[dict[str, object]]:
    customers = []
    for number in range(CUSTOMER_COUNT):
        area = rng.choice(AREAS)
        is_business = rng.random() < 0.2
        if is_business:
            name = f"{rng.choice(BUSINESS_NAMES)} Ltd"
            plan = rng.choice(BUSINESS_PLANS)
        else:
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            plan = rng.choice(HOME_PLANS)
        customers.append(
            {
                "id": f"C-{1001 + number}",
                "name": name,
                "phone": f"+30 69{rng.randint(0, 9)} {rng.randint(100, 999)}"
                f"{rng.randint(1000, 9999)}",
                "address": f"{rng.choice(area.streets)} {rng.randint(1, 180)}, "
                f"{area.region}",
                "plan": plan,
                "is_business": is_business,
                "_region": area.region,
            }
        )
    return customers


def make_tickets(
    rng: random.Random, customers: list[dict[str, object]]
) -> list[dict[str, object]]:
    elements_by_region: dict[str, list[tuple[str, str]]] = {}
    for eid, _kind, _location, status, region in ELEMENTS:
        elements_by_region.setdefault(region, []).append((eid, status))

    technicians_by_region: dict[str, list[str]] = {}
    for tid, _name, role, region in STAFF:
        if role == "field_technician":
            technicians_by_region.setdefault(region, []).append(tid)

    tickets = []
    for number in range(TICKET_COUNT):
        customer = rng.choice(customers)
        region = str(customer["_region"])
        element_id, element_status = rng.choice(elements_by_region[region])
        title, description = rng.choice(FAULTS)
        opened_at = NOW - timedelta(hours=rng.randint(1, 7 * 24))

        if element_status == "down" or customer["is_business"]:
            priority = rng.choice(["high", "critical"])
        else:
            priority = rng.choice(["low", "medium", "medium", "high"])

        status = rng.choices(["open", "in_progress", "resolved"], weights=[5, 3, 2])[0]
        assigned_to = (
            None
            if status == "open" and rng.random() < 0.5
            else rng.choice(technicians_by_region[region])
        )

        tickets.append(
            {
                "id": f"TCK-{number + 1:04d}",
                "title": title,
                "description": description.format(
                    time=opened_at.strftime("%H:%M"),
                    speed=rng.randint(2, 15),
                    minutes=rng.choice([5, 10, 20]),
                ),
                "priority": priority,
                "status": status,
                "customer_id": customer["id"],
                "element_id": element_id,
                "assigned_to": assigned_to,
                "opened_at": opened_at.isoformat(),
            }
        )
    return tickets


def generate(seed: int = RANDOM_SEED) -> SeedData:
    """Build the whole dataset. The same seed always gives the same data."""
    rng = random.Random(seed)
    customers = make_customers(rng)
    tickets = make_tickets(rng, customers)
    for customer in customers:
        del customer["_region"]
    return SeedData.model_validate(
        {
            "technicians": make_technicians(),
            "customers": customers,
            "network_elements": make_elements(),
            "tickets": tickets,
        }
    )


def main() -> None:
    data = generate()
    DEMO_DATA_PATH.write_text(data.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(data.technicians)} staff, {len(data.customers)} customers, "
        f"{len(data.network_elements)} network elements and {len(data.tickets)} "
        f"tickets to {DEMO_DATA_PATH}"
    )


if __name__ == "__main__":
    main()
