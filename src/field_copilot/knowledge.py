"""The knowledge base: procedure chunks stored as vectors in PostgreSQL (pgvector)."""

from typing import LiteralString

import psycopg
from langchain_core.embeddings import Embeddings
from psycopg.rows import class_row

from field_copilot.config import get_settings
from field_copilot.embeddings import create_embeddings
from field_copilot.models import FrozenModel, Role
from field_copilot.postgres import connect
from field_copilot.procedures import Chunk, chunk_procedure, load_procedures

# vector(384): the number of dimensions must match EMBEDDING_DIMENSIONS.
KNOWLEDGE_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS procedure_chunks (
    id            SERIAL PRIMARY KEY,
    procedure_id  TEXT NOT NULL,
    title         TEXT NOT NULL,
    section       TEXT NOT NULL,
    content       TEXT NOT NULL,
    roles         TEXT[] NOT NULL,
    embedding     vector(384) NOT NULL
);

CREATE INDEX IF NOT EXISTS procedure_chunks_embedding_idx
    ON procedure_chunks USING hnsw (embedding vector_cosine_ops);
"""

SEARCH_QUERY: LiteralString = """
SELECT procedure_id, title, section, content,
       embedding <=> %(question)s::vector AS distance
FROM procedure_chunks
WHERE %(role)s = ANY(roles)
ORDER BY distance
LIMIT %(limit)s
"""


class SearchHit(FrozenModel):
    """A chunk found by a search, with how far its meaning is from the question."""

    procedure_id: str
    title: str
    section: str
    content: str
    distance: float


def create_knowledge_schema(conn: psycopg.Connection) -> None:
    conn.execute(KNOWLEDGE_SCHEMA)


def all_chunks() -> list[Chunk]:
    """Every chunk of every procedure document."""
    return [
        chunk for procedure in load_procedures() for chunk in chunk_procedure(procedure)
    ]


def index_chunks(
    conn: psycopg.Connection, embeddings: Embeddings, chunks: list[Chunk]
) -> None:
    """Replace the knowledge base with these chunks and their vectors."""
    vectors = embeddings.embed_documents([chunk.text_to_embed for chunk in chunks])
    rows = [
        {**chunk.model_dump(), "roles": sorted(chunk.roles), "embedding": vector}
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("TRUNCATE procedure_chunks")
        cur.executemany(
            "INSERT INTO procedure_chunks"
            " (procedure_id, title, section, content, roles, embedding)"
            " VALUES (%(procedure_id)s, %(title)s, %(section)s, %(content)s,"
            " %(roles)s, %(embedding)s::vector)",
            rows,
        )


def search_chunks(
    conn: psycopg.Connection,
    embeddings: Embeddings,
    question: str,
    role: Role,
    limit: int = 3,
) -> list[SearchHit]:
    """The chunks closest in meaning to the question, among those the role may see."""
    params = {
        "question": embeddings.embed_query(question),
        "role": role,
        "limit": limit,
    }
    with conn.cursor(row_factory=class_row(SearchHit)) as cur:
        cur.execute(SEARCH_QUERY, params)
        return cur.fetchall()


def main() -> None:
    """Build the knowledge base from the procedure documents."""
    database_url = get_settings().database_url
    if database_url is None:
        raise SystemExit("Set DATABASE_URL in .env first.")
    chunks = all_chunks()
    with connect(database_url) as conn:
        create_knowledge_schema(conn)
        index_chunks(conn, create_embeddings(), chunks)
    print(f"Indexed {len(chunks)} chunks into the knowledge base.")


if __name__ == "__main__":
    main()
