"""The same behaviour, checked against every FieldRepository implementation."""

import os
from collections.abc import Iterator

import psycopg
import pytest

from field_copilot.models import TicketStatus
from field_copilot.postgres import (
    PostgresRepository,
    connect,
    create_schema,
    load_dataset,
)
from field_copilot.repository import FieldRepository, InMemoryRepository
from field_copilot.seed import SeedData

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql://field_copilot:field_copilot@localhost:5433/field_copilot_test",
)


@pytest.fixture(params=["memory", "postgres"])
def any_repo(
    request: pytest.FixtureRequest, seed: SeedData
) -> Iterator[FieldRepository]:
    if request.param == "memory":
        yield InMemoryRepository(seed)
        return

    try:
        conn = connect(TEST_DATABASE_URL)
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL test database is not running")
    with conn:
        create_schema(conn)
        load_dataset(conn, seed)
        yield PostgresRepository(conn)


def test_satisfies_the_protocol(any_repo: FieldRepository) -> None:
    assert isinstance(any_repo, FieldRepository)


def test_ticket_round_trip(any_repo: FieldRepository, seed: SeedData) -> None:
    assert any_repo.get_ticket("TCK-0001") == seed.tickets[0]


def test_related_records_are_found(any_repo: FieldRepository) -> None:
    customer = any_repo.get_customer("C-1001")
    element = any_repo.get_network_element("NE-OLT-07")
    technician = any_repo.get_technician("T-01")

    assert customer is not None and customer.name == "Maria Konstantinou"
    assert element is not None and element.status == "degraded"
    assert technician is not None and technician.name == "Nikos Pappas"


def test_unknown_ids_give_none(any_repo: FieldRepository) -> None:
    assert any_repo.get_ticket("TCK-9999") is None
    assert any_repo.get_customer("C-9999") is None
    assert any_repo.get_network_element("NE-NONE") is None
    assert any_repo.get_technician("T-99") is None


def test_open_tickets_are_sorted_by_urgency(any_repo: FieldRepository) -> None:
    ids = [t.id for t in any_repo.open_tickets()]
    assert ids == ["TCK-0002", "TCK-0001", "TCK-0003"]


def test_tickets_for_technician(any_repo: FieldRepository) -> None:
    assert [t.id for t in any_repo.tickets_for_technician("T-01")] == ["TCK-0001"]
    assert any_repo.tickets_for_technician("T-04") == []


def test_status_update_is_stored(any_repo: FieldRepository) -> None:
    updated = any_repo.update_ticket_status("TCK-0002", TicketStatus.RESOLVED)

    assert updated is not None
    assert updated.status is TicketStatus.RESOLVED
    stored = any_repo.get_ticket("TCK-0002")
    assert stored is not None
    assert stored.status is TicketStatus.RESOLVED
    assert [t.id for t in any_repo.open_tickets()] == ["TCK-0001", "TCK-0003"]


def test_updating_an_unknown_ticket_gives_none(any_repo: FieldRepository) -> None:
    assert any_repo.update_ticket_status("TCK-9999", TicketStatus.RESOLVED) is None
