"""The agent as a LangGraph graph: understand, then either clarify or use the model and tools."""

from collections.abc import Callable
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from field_copilot.understanding import QuestionAnalysis

CLARIFICATION_REQUEST = (
    "I'm not sure what you need. Could you name the ticket "
    "(for example TCK-0001) or say what you want to know?"
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    analysis: QuestionAnalysis | None


def build_agent(
    model: BaseChatModel,
    tools: list[BaseTool],
    system_prompt: str,
    analyse: Callable[[str], QuestionAnalysis],
) -> CompiledStateGraph:
    model_with_tools = model.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    def understand(state: AgentState) -> dict[str, QuestionAnalysis]:
        question = state["messages"][-1]
        assert isinstance(question, HumanMessage)
        return {"analysis": analyse(question.text)}

    def route_after_understanding(state: AgentState) -> str:
        analysis = state["analysis"]
        if analysis is not None and analysis.needs_clarification:
            return "clarify"
        return "model"

    def clarify(state: AgentState) -> dict[str, list[AnyMessage]]:
        return {"messages": [AIMessage(CLARIFICATION_REQUEST)]}

    def call_model(state: AgentState) -> dict[str, list[AnyMessage]]:
        prompt = system_prompt
        analysis = state["analysis"]
        if analysis is not None and analysis.ticket_id:
            prompt += f" The question is about ticket {analysis.ticket_id}."
        reply = model_with_tools.invoke([SystemMessage(prompt), *state["messages"]])
        return {"messages": [reply]}

    def run_tools(state: AgentState) -> dict[str, list[AnyMessage]]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        results = [tools_by_name[call["name"]].invoke(call) for call in last.tool_calls]
        return {"messages": results}

    def route_after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("understand", understand)
    graph.add_node("clarify", clarify)
    graph.add_node("model", call_model)
    graph.add_node("tools", run_tools)

    graph.add_edge(START, "understand")
    graph.add_conditional_edges(
        "understand", route_after_understanding, ["clarify", "model"]
    )
    graph.add_edge("clarify", END)
    graph.add_conditional_edges("model", route_after_model, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile()
