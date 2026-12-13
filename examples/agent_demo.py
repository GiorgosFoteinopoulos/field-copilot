"""Run the LangGraph agent for one technician and show every message it produces."""

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.config import get_settings
from field_copilot.llm import create_chat_model
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.tools import TOOLS_NEEDING_APPROVAL, build_tools
from field_copilot.understanding import analyse_question

QUESTIONS = [
    "Help",
    "What is my most urgent job, and how do I reach the customer?",
]


def main() -> None:
    repo = InMemoryRepository(load_seed())
    user = repo.get_technician("T-01")
    if user is None:
        raise SystemExit("Technician T-01 not found in the seed data.")

    model = create_chat_model(get_settings())
    agent = build_agent(
        model=model,
        tools=build_tools(repo, user),
        system_prompt=(
            f"You assist {user.name}, a field technician. "
            "Use the tools to look up facts. Never invent ticket data."
        ),
        analyse=lambda question, context: analyse_question(model, question, context),
        checkpointer=create_memory_checkpointer(),
        needs_approval=TOOLS_NEEDING_APPROVAL,
    )
    print(agent.get_graph().draw_mermaid())

    for number, question in enumerate(QUESTIONS):
        config: RunnableConfig = {
            "configurable": {"thread_id": f"demo-{number}"},
            "recursion_limit": 10,
        }
        result = agent.invoke({"messages": [HumanMessage(question)]}, config)
        print(f"\nAnalysis: {result['analysis']}")
        for message in result["messages"]:
            message.pretty_print()


if __name__ == "__main__":
    main()
