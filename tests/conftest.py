from pathlib import Path

import pytest

from field_copilot.repository import InMemoryRepository
from field_copilot.seed import SeedData, load_seed

TEST_DATA_PATH = Path(__file__).resolve().parent / "data" / "seed.json"


@pytest.fixture
def seed() -> SeedData:
    """The small, fixed dataset the tests are written against."""
    return load_seed(TEST_DATA_PATH)


@pytest.fixture
def repo(seed: SeedData) -> InMemoryRepository:
    return InMemoryRepository(seed)
