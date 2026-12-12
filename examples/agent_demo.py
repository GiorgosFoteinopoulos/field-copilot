"""Run the LangGraph agent for one technician and show every message it produces."""

from langchain_core.messages import HumanMessage

from field_copilot.agent import build_agent
from field_copilot.config import get_settings
from field_copilot.llm import create_chat_model
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.tools import build_tools


def main() -> None:
    repo = InMemoryRepository(load_seed())
    user = repo.get_technician("T-01")
    if user is None:
        raise SystemExit("Technician T-01 not found in the seed data.")

    agent = build_agent(
        model=create_chat_model(get_settings()),
        tools=build_tools(repo, user),
        system_prompt=(
            f"You assist {user.name}, a field technician. "
            "Use the tools to look up facts. Never invent ticket data."
        ),
    )
    print(agent.get_graph().draw_mermaid())

    question = HumanMessage(
        "What is my most urgent job, and how do I reach the customer?"
    )
    result = agent.invoke({"messages": [question]}, {"recursion_limit": 10})

    for message in result["messages"]:
        message.pretty_print()


if __name__ == "__main__":
    main()
