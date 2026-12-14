"""Chat with the agent in the terminal. The conversation is remembered until you quit."""

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.config import get_settings
from field_copilot.embeddings import create_embeddings
from field_copilot.knowledge import KnowledgeBase, PostgresKnowledgeBase
from field_copilot.llm import create_chat_model
from field_copilot.postgres import connect
from field_copilot.prompts import assistant_prompt
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.tools import TOOLS_NEEDING_APPROVAL, build_tools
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

    model = create_chat_model(settings)
    agent = build_agent(
        model=model,
        tools=build_tools(repo, user, knowledge),
        system_prompt=assistant_prompt(user, with_procedures=knowledge is not None),
        analyse=lambda question, context: analyse_question(model, question, context),
        checkpointer=create_memory_checkpointer(),
        needs_approval=TOOLS_NEEDING_APPROVAL,
    )
    config: RunnableConfig = {
        "configurable": {"thread_id": f"chat-{user.id}"},
        "recursion_limit": 10,
    }

    print(f"Field Copilot for {user.name}. Type 'quit' to leave.")
    if knowledge is None:
        print("No DATABASE_URL: repair procedures are not available.")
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
