from field_copilot.demo_data import generate
from field_copilot.seed import SeedData, find_broken_references, load_seed


def test_demo_file_is_valid_and_consistent() -> None:
    assert find_broken_references(load_seed()) == []


def test_demo_file_matches_the_generator() -> None:
    assert load_seed() == generate()


def test_generator_is_reproducible() -> None:
    assert generate() == generate()


def test_different_seeds_give_different_data() -> None:
    assert generate(seed=1) != generate(seed=2)


def test_demo_data_is_bigger_than_the_test_data(seed: SeedData) -> None:
    demo = load_seed()

    assert len(demo.tickets) > len(seed.tickets)
    assert len(demo.customers) > len(seed.customers)


def test_broken_references_are_reported(seed: SeedData) -> None:
    broken_ticket = seed.tickets[0].model_copy(update={"customer_id": "C-9999"})
    broken = seed.model_copy(update={"tickets": [broken_ticket]})

    assert find_broken_references(broken) == ["TCK-0001: unknown customer C-9999"]
