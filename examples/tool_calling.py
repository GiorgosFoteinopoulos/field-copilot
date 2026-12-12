"""Let Claude call our tools in a loop until it can answer."""

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from field_copilot.config import get_settings
from field_copilot.llm import create_chat_model
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.tools import build_tools

MAX_ROUNDS = 5


def main() -> None:
    repo = InMemoryRepository(load_seed())
    user = repo.get_technician("T-01")
    if user is None:
        raise SystemExit("Technician T-01 not found in the seed data.")

    tools = build_tools(repo, user)
    tools_by_name = {t.name: t for t in tools}
    model = create_chat_model(get_settings()).bind_tools(tools)

    messages: list[BaseMessage] = [
        SystemMessage(
            f"You assist {user.name}, a field technician. "
            "Use the tools to look up facts. Never invent ticket data."
        ),
        HumanMessage("What is my most urgent job, and how do I reach the customer?"),
    ]

    for round_number in range(1, MAX_ROUNDS + 1):
        reply = model.invoke(messages)
        messages.append(reply)

        if not reply.tool_calls:
            print(reply.text)
            return

        for call in reply.tool_calls:
            print(f"[round {round_number}] Claude calls {call['name']}{call['args']}")
            tool_message = tools_by_name[call["name"]].invoke(call)
            messages.append(tool_message)

    print("Stopped: too many tool rounds.")


if __name__ == "__main__":
    main()
