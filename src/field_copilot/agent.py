"""The agent as a LangGraph graph: a model node, a tools node, and the edges between them."""

from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_agent(
    model: BaseChatModel, tools: list[BaseTool], system_prompt: str
) -> CompiledStateGraph:
    model_with_tools = model.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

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
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route_after_model, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile()
