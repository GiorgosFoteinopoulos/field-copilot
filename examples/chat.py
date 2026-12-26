"""Chat with the agent in the terminal. The conversation is remembered until you quit."""

import uuid

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.config import get_settings
from field_copilot.embeddings import create_embeddings
from field_copilot.knowledge import KnowledgeBase, PostgresKnowledgeBase
from field_copilot.llm import create_analysis_model, create_answer_model
from field_copilot.postgres import connect
from field_copilot.prompts import assistant_prompt
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.tools import TOOLS_NEEDING_APPROVAL, build_tools
from field_copilot.tracing import (
    create_tracing_callbacks,
    shutdown_tracing,
    trace_metadata,
)
from field_copilot.understanding import analyse_question


def main() -> None:
    repo = InMemoryRepository(load_seed())
    user = repo.get_technician("T-01")
    if user is None:
        raise SystemExit("Technician T-01 not found in the seed data.")

    settings = get_settings()
    knowledge: KnowledgeBase | None = None
    if settings.database_url is not None:
        knowledge = PostgresKnowledgeBase(
            connect(settings.database_url), create_embeddings()
        )

    analysis_model = create_analysis_model(settings)
    agent = build_agent(
        model=create_answer_model(settings),
        tools=build_tools(repo, user, knowledge),
        system_prompt=assistant_prompt(user, with_procedures=knowledge is not None),
        analyse=lambda question, context: analyse_question(
            analysis_model, question, context
        ),
        checkpointer=create_memory_checkpointer(),
        needs_approval=TOOLS_NEEDING_APPROVAL,
    )
    thread_id = f"chat-{user.id}-{uuid.uuid4().hex[:8]}"
    callbacks = create_tracing_callbacks(settings, repo.all_customers())
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "callbacks": callbacks,
        "metadata": trace_metadata(user, thread_id),
        "recursion_limit": 10,
    }

    print(f"Field Copilot for {user.name}. Type 'quit' to leave.")
    if knowledge is None:
        print("No DATABASE_URL: repair procedures are not available.")
    if callbacks:
        print("Tracing to Langfuse.")
    try:
        chat_loop(agent, config)
    finally:
        if callbacks:
            shutdown_tracing(settings)


def chat_loop(agent: CompiledStateGraph, config: RunnableConfig) -> None:
    """Ask, answer and approve, until the user types quit."""
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        result = agent.invoke({"messages": [HumanMessage(question)]}, config)
        while "__interrupt__" in result:
            request = result["__interrupt__"][0].value
            for action in request["actions"]:
                print(f"Copilot wants to run {action['tool']} with {action['args']}")
            answer = input("Approve? (y/n): ").strip().lower()
            result = agent.invoke(Command(resume=answer == "y"), config)
        print(f"Copilot: {result['messages'][-1].text}")


if __name__ == "__main__":
    main()
