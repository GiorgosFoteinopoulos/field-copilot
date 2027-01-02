"""The agent as a LangGraph graph: the model and its tools, in a loop.

With `analyse`, a separate step first decides whether the question is too vague. Without
it, the question goes straight to the model, which asks for clarification itself.
"""

from collections.abc import Callable
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

REJECTED_ACTION = "Not done: the technician rejected this action."

from field_copilot.understanding import QuestionAnalysis

CLARIFICATION_REQUEST = (
    "I'm not sure what you need. Could you name the ticket "
    "(for example TCK-0001) or say what you want to know?"
)

STATE_TYPES_ALLOWED_IN_CHECKPOINTS = [
    ("field_copilot.understanding", "Intent"),
    ("field_copilot.understanding", "QuestionAnalysis"),
]


def create_serializer() -> JsonPlusSerializer:
    """How checkpointers turn our state into bytes, with our own types allowed."""
    return JsonPlusSerializer(
        allowed_msgpack_modules=STATE_TYPES_ALLOWED_IN_CHECKPOINTS
    )


def create_memory_checkpointer() -> InMemorySaver:
    """A checkpointer that keeps conversations in memory until the program stops."""
    return InMemorySaver(serde=create_serializer())


def describe_conversation(messages: list[AnyMessage], max_lines: int = 6) -> str:
    """Turn the earlier conversation into short plain text for the analysis step."""
    lines: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            lines.append(f"Technician: {message.text}")
        elif isinstance(message, AIMessage) and message.text:
            lines.append(f"Assistant: {message.text}")
    return "\n".join(lines[-max_lines:])


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    analysis: QuestionAnalysis | None


def build_agent(
    model: BaseChatModel,
    tools: list[BaseTool],
    system_prompt: str,
    analyse: Callable[[str, str], QuestionAnalysis] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    needs_approval: frozenset[str] = frozenset(),
) -> CompiledStateGraph:
    model_with_tools = model.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    def understand(state: AgentState) -> dict[str, QuestionAnalysis]:
        assert analyse is not None
        *earlier, question = state["messages"]
        assert isinstance(question, HumanMessage)
        context = describe_conversation(earlier)
        return {"analysis": analyse(question.text, context)}

    def route_after_understanding(state: AgentState) -> str:
        analysis = state["analysis"]
        if analysis is not None and analysis.needs_clarification:
            return "clarify"
        return "model"

    def clarify(state: AgentState) -> dict[str, list[AnyMessage]]:
        return {"messages": [AIMessage(CLARIFICATION_REQUEST)]}

    def call_model(state: AgentState) -> dict[str, list[AnyMessage]]:
        reply = model_with_tools.invoke(
            [SystemMessage(system_prompt), *state["messages"]]
        )
        return {"messages": [reply]}

    def run_tools(state: AgentState) -> dict[str, list[AnyMessage]]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        results = [tools_by_name[call["name"]].invoke(call) for call in last.tool_calls]
        return {"messages": results}

    def route_after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        if not (isinstance(last, AIMessage) and last.tool_calls):
            return END
        if any(call["name"] in needs_approval for call in last.tool_calls):
            return "approve"
        return "tools"

    def approve(state: AgentState) -> Command[Literal["tools", "model"]]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        actions = [
            {"tool": call["name"], "args": call["args"]}
            for call in last.tool_calls
            if call["name"] in needs_approval
        ]
        approved = interrupt({"actions": actions})
        if approved is True:
            return Command(goto="tools")
        rejections = [
            ToolMessage(REJECTED_ACTION, tool_call_id=call["id"])
            for call in last.tool_calls
        ]
        return Command(goto="model", update={"messages": rejections})

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", run_tools)
    graph.add_node("approve", approve)

    if analyse is None:
        graph.add_edge(START, "model")
    else:
        graph.add_node("understand", understand)
        graph.add_node("clarify", clarify)
        graph.add_edge(START, "understand")
        graph.add_conditional_edges(
            "understand", route_after_understanding, ["clarify", "model"]
        )
        graph.add_edge("clarify", END)

    graph.add_conditional_edges("model", route_after_model, ["tools", "approve", END])
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)
