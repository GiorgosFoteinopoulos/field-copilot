import pytest

from field_copilot.repository import InMemoryRepository
from field_copilot.seed import SeedData, load_seed


@pytest.fixture
def seed() -> SeedData:
    return load_seed()


@pytest.fixture
def repo(seed: SeedData) -> InMemoryRepository:
    return InMemoryRepository(seed)
