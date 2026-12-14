from collections.abc import Iterator

import psycopg
import pytest
from fakes import KeywordEmbeddings

from field_copilot.embeddings import EMBEDDING_DIMENSIONS
from field_copilot.knowledge import (
    KNOWLEDGE_SCHEMA,
    PostgresKnowledgeBase,
    all_chunks,
    create_knowledge_schema,
    index_chunks,
    search_chunks,
)
from field_copilot.models import Role
from field_copilot.postgres import connect
from field_copilot.procedures import load_procedures

EMBEDDINGS = KeywordEmbeddings(
    ["los", "fibre", "ont", "vdsl", "noise", "battery", "generator", "outage", "router"]
)


@pytest.fixture
def conn(test_database_url: str) -> Iterator[psycopg.Connection]:
    """A test database holding the knowledge base, built with the fake embeddings."""
    with connect(test_database_url) as conn:
        create_knowledge_schema(conn)
        index_chunks(conn, EMBEDDINGS, all_chunks())
        yield conn


def roles_by_procedure() -> dict[str, frozenset[Role]]:
    return {p.id: p.roles for p in load_procedures()}


def test_schema_matches_the_embedding_size() -> None:
    assert f"vector({EMBEDDING_DIMENSIONS})" in KNOWLEDGE_SCHEMA


def test_search_finds_the_matching_procedure(conn: psycopg.Connection) -> None:
    hits = search_chunks(
        conn, EMBEDDINGS, "Red LOS light on the fibre ONT", Role.FIELD_TECHNICIAN
    )

    assert hits[0].procedure_id == "ont-red-los"
    assert hits == sorted(hits, key=lambda hit: hit.distance)


def test_search_returns_at_most_the_limit(conn: psycopg.Connection) -> None:
    hits = search_chunks(conn, EMBEDDINGS, "router", Role.TEAM_LEAD, limit=2)

    assert len(hits) == 2


@pytest.mark.parametrize("role", list(Role))
def test_search_only_returns_chunks_the_role_may_see(
    conn: psycopg.Connection, role: Role
) -> None:
    allowed = roles_by_procedure()

    hits = search_chunks(conn, EMBEDDINGS, "battery generator outage", role, limit=20)

    assert hits
    assert all(role in allowed[hit.procedure_id] for hit in hits)


def test_dispatcher_never_gets_cabinet_power_work(conn: psycopg.Connection) -> None:
    hits = search_chunks(conn, EMBEDDINGS, "battery generator", Role.DISPATCHER)

    assert "cabinet-on-battery" not in {hit.procedure_id for hit in hits}


def test_indexing_again_replaces_the_old_chunks(conn: psycopg.Connection) -> None:
    index_chunks(conn, EMBEDDINGS, all_chunks())

    count = conn.execute("SELECT count(*) FROM procedure_chunks").fetchone()

    assert count == (len(all_chunks()),)


def test_knowledge_base_drops_weak_matches(conn: psycopg.Connection) -> None:
    knowledge = PostgresKnowledgeBase(conn, EMBEDDINGS, max_distance=0.4)

    assert knowledge.search("battery generator", Role.DISPATCHER) == []

    hits = knowledge.search("battery generator", Role.FIELD_TECHNICIAN)
    assert hits
    assert all(hit.distance <= 0.4 for hit in hits)
