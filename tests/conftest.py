import os
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from langchain_core.callbacks import BaseCallbackHandler

from field_copilot.api import app, get_tracing_callbacks
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import SeedData, load_seed

TEST_DATA_PATH = Path(__file__).resolve().parent / "data" / "seed.json"


def no_callbacks() -> list[BaseCallbackHandler]:
    return []


@pytest.fixture(autouse=True)
def no_tracing() -> Iterator[None]:
    """Tests never send traces to Langfuse, even when .env holds Langfuse keys."""
    app.dependency_overrides[get_tracing_callbacks] = no_callbacks
    yield
    app.dependency_overrides.pop(get_tracing_callbacks, None)


@pytest.fixture
def seed() -> SeedData:
    """The small, fixed dataset the tests are written against."""
    return load_seed(TEST_DATA_PATH)


@pytest.fixture
def repo(seed: SeedData) -> InMemoryRepository:
    return InMemoryRepository(seed)


@pytest.fixture
def test_database_url() -> str:
    """The test database's URL. Skips the test if PostgreSQL is not running.

    On a CI server (where the CI variable is set) a missing database is an error
    instead, so the database tests can never be skipped there without anyone noticing.
    """
    url = os.environ.get(
        "TEST_DATABASE_URL",
        "postgresql://field_copilot:field_copilot@localhost:5433/field_copilot_test",
    )
    try:
        psycopg.connect(url).close()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("PostgreSQL test database is not running")
    return url
