from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import Field

from field_copilot.agent import (
    CLARIFICATION_REQUEST,
    REJECTED_ACTION,
    build_agent,
    create_memory_checkpointer,
    describe_conversation,
)
from field_copilot.models import TicketStatus
from field_copilot.repository import InMemoryRepository
from field_copilot.tools import TOOLS_NEEDING_APPROVAL, build_tools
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
        analyse=lambda question, context: analysis,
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


def test_without_analysis_the_question_goes_straight_to_the_model(
    repo: InMemoryRepository,
) -> None:
    user = repo.get_technician("T-01")
    assert user is not None
    agent = build_agent(
        model=FakeToolModel(messages=iter([AIMessage("Which ticket do you mean?")])),
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
    )

    steps = list(agent.stream({"messages": [HumanMessage("It is not working")]}))

    assert [list(step) for step in steps] == [["model"]]


def build_remembering_agent(
    repo: InMemoryRepository,
    replies: list[AIMessage],
    analyses: list[QuestionAnalysis],
) -> CompiledStateGraph:
    user = repo.get_technician("T-01")
    assert user is not None
    remaining = iter(analyses)
    return build_agent(
        model=FakeToolModel(messages=iter(replies)),
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
        analyse=lambda question, context: next(remaining),
        checkpointer=create_memory_checkpointer(),
    )


def thread(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def test_same_thread_remembers_the_conversation(repo: InMemoryRepository) -> None:
    agent = build_remembering_agent(
        repo,
        replies=[AIMessage("First answer."), AIMessage("Second answer.")],
        analyses=[CLEAR, CLEAR],
    )

    agent.invoke({"messages": [HumanMessage("First question")]}, thread("t1"))
    result = agent.invoke({"messages": [HumanMessage("Second question")]}, thread("t1"))

    assert [m.text for m in result["messages"]] == [
        "First question",
        "First answer.",
        "Second question",
        "Second answer.",
    ]


def test_different_threads_are_separate(repo: InMemoryRepository) -> None:
    agent = build_remembering_agent(
        repo,
        replies=[AIMessage("Answer one."), AIMessage("Answer two.")],
        analyses=[CLEAR, CLEAR],
    )

    agent.invoke({"messages": [HumanMessage("Question one")]}, thread("t1"))
    result = agent.invoke({"messages": [HumanMessage("Question two")]}, thread("t2"))

    assert len(result["messages"]) == 2


def test_clarification_then_follow_up(repo: InMemoryRepository) -> None:
    agent = build_remembering_agent(
        repo,
        replies=[ASK_FOR_TICKET, AIMessage("Here is TCK-0001.")],
        analyses=[VAGUE, CLEAR],
    )

    first = agent.invoke({"messages": [HumanMessage("Help")]}, thread("t1"))
    assert first["messages"][-1].text == CLARIFICATION_REQUEST

    second = agent.invoke({"messages": [HumanMessage("TCK-0001")]}, thread("t1"))
    assert second["messages"][-1].text == "Here is TCK-0001."
    assert second["analysis"] == CLEAR

    saved = agent.get_state(thread("t1"))
    assert len(saved.values["messages"]) == 6


def test_describe_conversation_keeps_only_human_and_answer_text() -> None:
    messages = [
        HumanMessage("my most urgent ticket"),
        ASK_FOR_TICKET,
        ToolMessage("{...}", tool_call_id="c1"),
        AIMessage("Your most urgent ticket is TCK-0001."),
    ]

    assert describe_conversation(messages) == (
        "Technician: my most urgent ticket\n"
        "Assistant: Your most urgent ticket is TCK-0001."
    )


def test_follow_up_question_is_analysed_with_context(repo: InMemoryRepository) -> None:
    seen: list[tuple[str, str]] = []

    def recording_analyse(question: str, context: str) -> QuestionAnalysis:
        seen.append((question, context))
        return CLEAR

    user = repo.get_technician("T-01")
    assert user is not None
    agent = build_agent(
        model=FakeToolModel(messages=iter([AIMessage("A1."), AIMessage("A2.")])),
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
        analyse=recording_analyse,
        checkpointer=create_memory_checkpointer(),
    )

    agent.invoke({"messages": [HumanMessage("my urgent ticket")]}, thread("t1"))
    agent.invoke({"messages": [HumanMessage("and the phone?")]}, thread("t1"))

    assert seen == [
        ("my urgent ticket", ""),
        ("and the phone?", "Technician: my urgent ticket\nAssistant: A1."),
    ]


class RecordingFakeModel(FakeToolModel):
    """A fake model that also remembers the system prompt of every call."""

    system_prompts: list[str] = Field(default_factory=list)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.system_prompts.append(messages[0].text)
        return super()._generate(messages, stop, run_manager, **kwargs)


def test_system_prompt_stays_the_same_across_turns(repo: InMemoryRepository) -> None:
    user = repo.get_technician("T-01")
    assert user is not None
    model = RecordingFakeModel(messages=iter([AIMessage("A1."), AIMessage("A2.")]))
    analyses = iter([CLEAR, CLEAR.model_copy(update={"ticket_id": "TCK-0003"})])
    agent = build_agent(
        model=model,
        tools=build_tools(repo, user),
        system_prompt="Stable prompt.",
        analyse=lambda question, context: next(analyses),
        checkpointer=create_memory_checkpointer(),
    )

    agent.invoke({"messages": [HumanMessage("first")]}, thread("t1"))
    agent.invoke({"messages": [HumanMessage("second")]}, thread("t1"))

    assert model.system_prompts == ["Stable prompt.", "Stable prompt."]


ASK_TO_RESOLVE = AIMessage(
    content="",
    tool_calls=[
        {"name": "resolve_ticket", "args": {"ticket_id": "TCK-0001"}, "id": "c2"}
    ],
)


def build_approval_agent(
    repo: InMemoryRepository, replies: list[AIMessage]
) -> CompiledStateGraph:
    user = repo.get_technician("T-01")
    assert user is not None
    return build_agent(
        model=FakeToolModel(messages=iter(replies)),
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
        analyse=lambda question, context: CLEAR,
        checkpointer=create_memory_checkpointer(),
        needs_approval=TOOLS_NEEDING_APPROVAL,
    )


def ticket_status(repo: InMemoryRepository) -> TicketStatus:
    ticket = repo.get_ticket("TCK-0001")
    assert ticket is not None
    return ticket.status


def test_action_pauses_for_approval(repo: InMemoryRepository) -> None:
    agent = build_approval_agent(repo, [ASK_TO_RESOLVE])

    result = agent.invoke({"messages": [HumanMessage("It's fixed")]}, thread("t1"))

    assert result["__interrupt__"][0].value == {
        "actions": [{"tool": "resolve_ticket", "args": {"ticket_id": "TCK-0001"}}]
    }
    assert agent.get_state(thread("t1")).next == ("approve",)
    assert ticket_status(repo) is TicketStatus.IN_PROGRESS


def test_approved_action_runs(repo: InMemoryRepository) -> None:
    agent = build_approval_agent(repo, [ASK_TO_RESOLVE, AIMessage("Resolved.")])
    agent.invoke({"messages": [HumanMessage("It's fixed")]}, thread("t1"))

    result = agent.invoke(Command(resume=True), thread("t1"))

    assert ticket_status(repo) is TicketStatus.RESOLVED
    assert result["messages"][-1].text == "Resolved."


def test_rejected_action_does_not_run(repo: InMemoryRepository) -> None:
    agent = build_approval_agent(repo, [ASK_TO_RESOLVE, AIMessage("Left it open.")])
    agent.invoke({"messages": [HumanMessage("It's fixed")]}, thread("t1"))

    result = agent.invoke(Command(resume=False), thread("t1"))

    assert ticket_status(repo) is TicketStatus.IN_PROGRESS
    assert result["messages"][-2].text == REJECTED_ACTION
    assert result["messages"][-1].text == "Left it open."


def test_read_only_tools_need_no_approval(repo: InMemoryRepository) -> None:
    agent = build_approval_agent(repo, [ASK_FOR_TICKET, AIMessage("Done.")])

    result = agent.invoke({"messages": [HumanMessage("Show TCK-0001")]}, thread("t1"))

    assert "__interrupt__" not in result
    assert result["messages"][-1].text == "Done."


def test_an_old_conversation_waiting_for_approval_continues_without_analysis(
    repo: InMemoryRepository,
) -> None:
    """Conversations saved before the analysis call was removed must still work."""
    user = repo.get_technician("T-01")
    assert user is not None
    checkpointer = create_memory_checkpointer()

    def agent(
        reply: AIMessage,
        analyse: Callable[[str, str], QuestionAnalysis] | None = None,
    ) -> CompiledStateGraph:
        return build_agent(
            model=FakeToolModel(messages=iter([reply])),
            tools=build_tools(repo, user),
            system_prompt="Test prompt.",
            analyse=analyse,
            checkpointer=checkpointer,
            needs_approval=TOOLS_NEEDING_APPROVAL,
        )

    before = agent(ASK_TO_RESOLVE, analyse=lambda question, context: CLEAR)
    before.invoke({"messages": [HumanMessage("It's fixed")]}, thread("t1"))
    after = agent(AIMessage("TCK-0001 is resolved."))
    result = after.invoke(Command(resume=True), thread("t1"))

    assert result["messages"][-1].text == "TCK-0001 is resolved."
    assert ticket_status(repo) is TicketStatus.RESOLVED
