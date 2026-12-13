from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from field_copilot.access import HIDDEN
from field_copilot.api import app, get_repository
from field_copilot.repository import InMemoryRepository


@pytest.fixture
def client(repo: InMemoryRepository) -> Iterator[TestClient]:
    app.dependency_overrides[get_repository] = lambda: repo
    yield TestClient(app)
    app.dependency_overrides.clear()


def as_user(user_id: str) -> dict[str, str]:
    return {"X-User-Id": user_id}


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_me_returns_the_calling_user(client: TestClient) -> None:
    response = client.get("/me", headers=as_user("T-03"))

    assert response.status_code == 200
    assert response.json()["role"] == "team_lead"


def test_missing_user_header_is_rejected(client: TestClient) -> None:
    assert client.get("/me").status_code == 422


def test_unknown_user_is_unauthorized(client: TestClient) -> None:
    assert client.get("/me", headers=as_user("T-99")).status_code == 401


@pytest.mark.parametrize(
    ("user_id", "expected_ids"),
    [
        ("T-01", ["TCK-0001"]),
        ("T-03", ["TCK-0002", "TCK-0001", "TCK-0003"]),
    ],
)
def test_ticket_list_depends_on_the_role(
    client: TestClient, user_id: str, expected_ids: list[str]
) -> None:
    response = client.get("/tickets", headers=as_user(user_id))

    assert [t["id"] for t in response.json()] == expected_ids


@pytest.mark.parametrize(
    ("user_id", "ticket_id", "expected_status"),
    [
        ("T-01", "TCK-0001", 200),
        ("T-01", "TCK-0003", 403),
        ("T-04", "TCK-9999", 404),
    ],
)
def test_ticket_details_status_codes(
    client: TestClient, user_id: str, ticket_id: str, expected_status: int
) -> None:
    response = client.get(f"/tickets/{ticket_id}", headers=as_user(user_id))
    assert response.status_code == expected_status


def test_team_lead_sees_redacted_contact_details(client: TestClient) -> None:
    response = client.get("/tickets/TCK-0001", headers=as_user("T-03"))

    customer = response.json()["customer"]
    assert customer["name"] == "Maria Konstantinou"
    assert customer["phone"] == HIDDEN
