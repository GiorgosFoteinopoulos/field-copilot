"""PostgreSQL storage: the same FieldRepository protocol, backed by a real database."""

from typing import LiteralString

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import DictRow, class_row, dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

from field_copilot.agent import create_serializer
from field_copilot.config import get_settings
from field_copilot.models import (
    Customer,
    NetworkElement,
    Technician,
    Ticket,
    TicketStatus,
)
from field_copilot.repository import urgency_key
from field_copilot.seed import SeedData, load_seed

SCHEMA = """
CREATE TABLE IF NOT EXISTS technicians (
    id      TEXT PRIMARY KEY,
    name    TEXT NOT NULL,
    role    TEXT NOT NULL,
    region  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    phone        TEXT NOT NULL,
    address      TEXT NOT NULL,
    plan         TEXT NOT NULL,
    is_business  BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS network_elements (
    id        TEXT PRIMARY KEY,
    kind      TEXT NOT NULL,
    location  TEXT NOT NULL,
    status    TEXT NOT NULL CHECK (status IN ('up', 'degraded', 'down'))
);

CREATE TABLE IF NOT EXISTS tickets (
    id           TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    description  TEXT NOT NULL,
    priority     TEXT NOT NULL,
    status       TEXT NOT NULL,
    customer_id  TEXT NOT NULL REFERENCES customers (id),
    element_id   TEXT NOT NULL REFERENCES network_elements (id),
    assigned_to  TEXT REFERENCES technicians (id),
    opened_at    TIMESTAMPTZ NOT NULL
);
"""


def connect(database_url: str) -> psycopg.Connection:
    """Open a connection that commits every statement on its own."""
    return psycopg.connect(database_url, autocommit=True)


def create_pool(database_url: str) -> ConnectionPool[psycopg.Connection[DictRow]]:
    """A pool of connections, set up the way LangGraph's Postgres checkpointer needs."""
    return ConnectionPool(
        database_url,
        connection_class=psycopg.Connection[DictRow],
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )


def create_postgres_checkpointer(
    pool: ConnectionPool[psycopg.Connection[DictRow]],
) -> PostgresSaver:
    """A checkpointer that stores conversations in PostgreSQL tables."""
    checkpointer = PostgresSaver(pool, serde=create_serializer())
    checkpointer.setup()
    return checkpointer


def create_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def load_dataset(conn: psycopg.Connection, data: SeedData) -> None:
    """Replace everything in the tables with this dataset, all or nothing."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("TRUNCATE tickets, customers, network_elements, technicians")
        cur.executemany(
            "INSERT INTO technicians (id, name, role, region)"
            " VALUES (%(id)s, %(name)s, %(role)s, %(region)s)",
            [t.model_dump() for t in data.technicians],
        )
        cur.executemany(
            "INSERT INTO customers (id, name, phone, address, plan, is_business)"
            " VALUES (%(id)s, %(name)s, %(phone)s, %(address)s, %(plan)s,"
            " %(is_business)s)",
            [c.model_dump() for c in data.customers],
        )
        cur.executemany(
            "INSERT INTO network_elements (id, kind, location, status)"
            " VALUES (%(id)s, %(kind)s, %(location)s, %(status)s)",
            [e.model_dump() for e in data.network_elements],
        )
        cur.executemany(
            "INSERT INTO tickets (id, title, description, priority, status,"
            " customer_id, element_id, assigned_to, opened_at)"
            " VALUES (%(id)s, %(title)s, %(description)s, %(priority)s, %(status)s,"
            " %(customer_id)s, %(element_id)s, %(assigned_to)s, %(opened_at)s)",
            [t.model_dump() for t in data.tickets],
        )


class PostgresRepository:
    """A FieldRepository that reads and writes PostgreSQL tables."""

    def __init__(self, conn: psycopg.Connection) -> None:
        self._conn = conn

    def _fetch_one[M: BaseModel](
        self, model: type[M], query: LiteralString, value: str
    ) -> M | None:
        with self._conn.cursor(row_factory=class_row(model)) as cur:
            return cur.execute(query, (value,)).fetchone()

    def _fetch_tickets(self, query: LiteralString, value: str) -> list[Ticket]:
        with self._conn.cursor(row_factory=class_row(Ticket)) as cur:
            tickets = cur.execute(query, (value,)).fetchall()
        return sorted(tickets, key=urgency_key)

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        return self._fetch_one(Ticket, "SELECT * FROM tickets WHERE id = %s", ticket_id)

    def get_customer(self, customer_id: str) -> Customer | None:
        return self._fetch_one(
            Customer, "SELECT * FROM customers WHERE id = %s", customer_id
        )

    def all_customers(self) -> list[Customer]:
        with self._conn.cursor(row_factory=class_row(Customer)) as cur:
            return cur.execute("SELECT * FROM customers ORDER BY id").fetchall()

    def get_network_element(self, element_id: str) -> NetworkElement | None:
        return self._fetch_one(
            NetworkElement, "SELECT * FROM network_elements WHERE id = %s", element_id
        )

    def get_technician(self, technician_id: str) -> Technician | None:
        return self._fetch_one(
            Technician, "SELECT * FROM technicians WHERE id = %s", technician_id
        )

    def tickets_for_technician(self, technician_id: str) -> list[Ticket]:
        return self._fetch_tickets(
            "SELECT * FROM tickets WHERE assigned_to = %s", technician_id
        )

    def open_tickets(self) -> list[Ticket]:
        return self._fetch_tickets(
            "SELECT * FROM tickets WHERE status <> %s", TicketStatus.RESOLVED
        )

    def update_ticket_status(
        self, ticket_id: str, status: TicketStatus
    ) -> Ticket | None:
        with self._conn.cursor(row_factory=class_row(Ticket)) as cur:
            return cur.execute(
                "UPDATE tickets SET status = %s WHERE id = %s RETURNING *",
                (status, ticket_id),
            ).fetchone()


def main() -> None:
    """Create the tables and fill them with the demo data."""
    database_url = get_settings().database_url
    if database_url is None:
        raise SystemExit("Set DATABASE_URL in .env first.")
    data = load_seed()
    with connect(database_url) as conn:
        create_schema(conn)
        load_dataset(conn, data)
    print(f"Loaded {len(data.tickets)} tickets into PostgreSQL.")


if __name__ == "__main__":
    main()
