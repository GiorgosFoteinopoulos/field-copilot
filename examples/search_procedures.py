"""Search the knowledge base by meaning, as different roles."""

from field_copilot.config import get_settings
from field_copilot.embeddings import create_embeddings
from field_copilot.knowledge import search_chunks
from field_copilot.models import Role
from field_copilot.postgres import connect

QUESTIONS = [
    ("the light on the fibre box is red", Role.FIELD_TECHNICIAN),
    ("internet is slow on a copper phone line", Role.FIELD_TECHNICIAN),
    ("what should I tell customers when a whole area is down?", Role.DISPATCHER),
    ("the street cabinet lost its power", Role.FIELD_TECHNICIAN),
    ("the street cabinet lost its power", Role.DISPATCHER),
]


def main() -> None:
    database_url = get_settings().database_url
    if database_url is None:
        raise SystemExit("Set DATABASE_URL in .env first.")
    embeddings = create_embeddings()
    with connect(database_url) as conn:
        for question, role in QUESTIONS:
            print(f"\n{question}  (as {role})")
            for hit in search_chunks(conn, embeddings, question, role):
                print(f"  {hit.distance:.3f}  {hit.title}: {hit.section}")


if __name__ == "__main__":
    main()
