import pytest

from field_copilot.seed import SeedData, load_seed


@pytest.fixture
def seed() -> SeedData:
    return load_seed()
