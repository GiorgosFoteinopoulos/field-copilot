from fakes import FakeKnowledgeBase
from langchain_core.tools import BaseTool

from field_copilot.knowledge import KnowledgeBase, SearchHit
from field_copilot.models import Role
from field_copilot.repository import InMemoryRepository
from field_copilot.tools import NO_PROCEDURE_FOUND, build_tools

HIT = SearchHit(
    procedure_id="ont-red-los",
    title="Red LOS light on a fibre ONT",
    section="Steps",
    content="1. Check the patch cable.",
    distance=0.2,
)


def tools_for(
    repo: InMemoryRepository, user_id: str, knowledge: KnowledgeBase | None
) -> dict[str, BaseTool]:
    user = repo.get_technician(user_id)
    assert user is not None
    return {t.name: t for t in build_tools(repo, user, knowledge)}


def test_search_tool_is_left_out_without_a_knowledge_base(
    repo: InMemoryRepository,
) -> None:
    assert "search_procedures" not in tools_for(repo, "T-01", None)


def test_search_tool_takes_only_the_question(repo: InMemoryRepository) -> None:
    tools = tools_for(repo, "T-01", FakeKnowledgeBase([HIT]))

    assert set(tools["search_procedures"].args) == {"question"}


def test_search_uses_the_callers_role(repo: InMemoryRepository) -> None:
    knowledge = FakeKnowledgeBase([HIT])
    tool = tools_for(repo, "T-04", knowledge)["search_procedures"]

    tool.invoke({"question": "red light on the box"})

    assert knowledge.searches == [("red light on the box", Role.DISPATCHER)]


def test_hits_are_shown_with_their_procedure(repo: InMemoryRepository) -> None:
    tool = tools_for(repo, "T-01", FakeKnowledgeBase([HIT, HIT]))["search_procedures"]

    result = tool.invoke({"question": "red light"})

    block = (
        "Procedure: Red LOS light on a fibre ONT\n"
        "Section: Steps\n"
        "1. Check the patch cable."
    )
    assert result == f"{block}\n\n{block}"


def test_no_match_tells_the_model_not_to_make_up_steps(
    repo: InMemoryRepository,
) -> None:
    tool = tools_for(repo, "T-01", FakeKnowledgeBase([]))["search_procedures"]

    assert tool.invoke({"question": "how do I fly a drone?"}) == NO_PROCEDURE_FOUND
