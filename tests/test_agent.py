from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from field_copilot.agent import CLARIFICATION_REQUEST, build_agent
from field_copilot.repository import InMemoryRepository
from field_copilot.tools import build_tools
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(
    intent=Intent.TICKET_DETAILS, ticket_id="TCK-0001", needs_clarification=False
)
VAGUE = QuestionAnalysis(intent=Intent.OTHER, needs_clarification=True)


class FakeToolModel(GenericFakeChatModel):
    """A fake chat model that replays prepared replies and accepts tools."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "FakeToolModel":
        return self


def run_agent(
    repo: InMemoryRepository,
    user_id: str,
    replies: list[AIMessage],
    analysis: QuestionAnalysis = CLEAR,
) -> dict[str, Any]:
    user = repo.get_technician(user_id)
    assert user is not None
    agent = build_agent(
        model=FakeToolModel(messages=iter(replies)),
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
        analyse=lambda question: analysis,
    )
    return agent.invoke({"messages": [HumanMessage("Tell me about TCK-0001")]})


ASK_FOR_TICKET = AIMessage(
    content="",
    tool_calls=[
        {"name": "get_ticket_details", "args": {"ticket_id": "TCK-0001"}, "id": "c1"}
    ],
)


def test_agent_runs_tool_then_answers(repo: InMemoryRepository) -> None:
    result = run_agent(repo, "T-01", [ASK_FOR_TICKET, AIMessage("Done.")])
    messages = result["messages"]

    assert [type(m).__name__ for m in messages] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
    ]
    assert "Maria Konstantinou" in messages[2].text
    assert messages[-1].content == "Done."


def test_agent_stops_when_model_needs_no_tools(repo: InMemoryRepository) -> None:
    result = run_agent(repo, "T-01", [AIMessage("No tools needed.")])
    assert len(result["messages"]) == 2


def test_access_rules_still_apply_inside_the_graph(repo: InMemoryRepository) -> None:
    result = run_agent(repo, "T-02", [ASK_FOR_TICKET, AIMessage("Done.")])
    tool_message = result["messages"][2]

    assert isinstance(tool_message, ToolMessage)
    assert tool_message.text.startswith("Error:")


def test_analysis_is_kept_in_the_state(repo: InMemoryRepository) -> None:
    result = run_agent(repo, "T-01", [AIMessage("Done.")])
    assert result["analysis"] == CLEAR


def test_vague_question_is_answered_with_a_clarification(
    repo: InMemoryRepository,
) -> None:
    result = run_agent(repo, "T-01", replies=[], analysis=VAGUE)

    assert len(result["messages"]) == 2
    assert result["messages"][-1].content == CLARIFICATION_REQUEST
