import pytest
from langchain_core.tools import BaseTool

from field_copilot.access import HIDDEN
from field_copilot.repository import InMemoryRepository
from field_copilot.tools import build_tools


def tools_for(repo: InMemoryRepository, user_id: str) -> dict[str, BaseTool]:
    user = repo.get_technician(user_id)
    assert user is not None
    return {t.name: t for t in build_tools(repo, user)}


def test_tool_names_and_arguments(repo: InMemoryRepository) -> None:
    tools = tools_for(repo, "T-01")

    assert set(tools) == {"get_ticket_details", "list_my_tickets"}
    assert set(tools["get_ticket_details"].args) == {"ticket_id"}
    assert tools["list_my_tickets"].args == {}


def test_ticket_details_for_the_assigned_technician(repo: InMemoryRepository) -> None:
    result = tools_for(repo, "T-01")["get_ticket_details"].invoke(
        {"ticket_id": "TCK-0001"}
    )
    assert "+30 690 000 0001" in result


@pytest.mark.parametrize(
    ("user_id", "expected"),
    [
        ("T-02", "Error: T-02 (field_technician) may not view TCK-0001"),
        ("T-03", HIDDEN),
    ],
)
def test_access_rules_apply_inside_the_tool(
    repo: InMemoryRepository, user_id: str, expected: str
) -> None:
    result = tools_for(repo, user_id)["get_ticket_details"].invoke(
        {"ticket_id": "TCK-0001"}
    )
    assert expected in result


def test_unknown_ticket_returns_an_error_message(repo: InMemoryRepository) -> None:
    result = tools_for(repo, "T-04")["get_ticket_details"].invoke(
        {"ticket_id": "TCK-9999"}
    )
    assert result == "Error: No ticket with id 'TCK-9999'"


def test_list_my_tickets(repo: InMemoryRepository) -> None:
    assert tools_for(repo, "T-01")["list_my_tickets"].invoke({}) == (
        "TCK-0001 [high] No internet since this morning"
    )
    assert tools_for(repo, "T-04")["list_my_tickets"].invoke({}) == (
        "No tickets are assigned to you."
    )
