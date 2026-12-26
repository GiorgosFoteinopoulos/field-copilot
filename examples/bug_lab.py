"""Run four broken agent conversations and send their traces to Langfuse.

No real model is called: a scripted fake model plays Claude's part, so every run is
free and always fails in the same way. Open Langfuse afterwards and filter by the
tag "bug-lab" to see what each kind of failure looks like in a trace.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.config import get_settings
from field_copilot.models import Technician, Ticket
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.tools import build_tools
from field_copilot.tracing import (
    create_tracing_callbacks,
    shutdown_tracing,
    trace_metadata,
)
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.TICKET_DETAILS, needs_clarification=False)


class ScriptedModel(GenericFakeChatModel):
    """Plays the model's part with prepared replies, and accepts tools."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedModel":
        return self


class BrokenRepository(InMemoryRepository):
    """A repository whose database has gone away."""

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        raise ConnectionError("database unreachable")


def tool_call(name: str, args: dict[str, Any], call_id: str = "c1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def run_scenario(
    name: str,
    repo: InMemoryRepository,
    user: Technician,
    question: str,
    replies: list[AIMessage],
    session_id: str,
) -> None:
    """Run one conversation turn and print how it ended."""
    settings = get_settings()
    agent = build_agent(
        model=ScriptedModel(messages=iter(replies)),
        tools=build_tools(repo, user),
        system_prompt="You assist field technicians.",
        analyse=lambda question, context: CLEAR,
        checkpointer=create_memory_checkpointer(),
    )
    config: RunnableConfig = {
        "configurable": {"thread_id": f"{session_id}-{name}"},
        "callbacks": create_tracing_callbacks(settings, repo.all_customers()),
        "metadata": {
            **trace_metadata(user, session_id),
            "langfuse_tags": [str(user.role), "bug-lab", name],
        },
        "recursion_limit": 8,
    }
    try:
        result = agent.invoke({"messages": [HumanMessage(question)]}, config)
        print(f"{name:15} answered: {result['messages'][-1].text}")
    except (ConnectionError, GraphRecursionError) as error:
        print(f"{name:15} FAILED: {type(error).__name__}: {error}")


def main() -> None:
    settings = get_settings()
    seed = load_seed()
    repo = InMemoryRepository(seed)
    if not create_tracing_callbacks(settings, repo.all_customers()):
        raise SystemExit("Set the LANGFUSE_* keys in .env first.")

    user = repo.get_technician("T-01")
    if user is None:
        raise SystemExit("Technician T-01 not found in the demo data.")
    someone_elses = next(
        t for t in repo.open_tickets() if t.assigned_to not in (None, user.id)
    )
    session_id = f"bug-lab-{datetime.now():%Y%m%d-%H%M%S}"

    run_scenario(
        "unknown-ticket",
        repo,
        user,
        "Show me TCK-9999",
        [
            tool_call("get_ticket_details", {"ticket_id": "TCK-9999"}),
            AIMessage("I could not find TCK-9999. Please check the number."),
        ],
        session_id,
    )
    run_scenario(
        "access-denied",
        repo,
        user,
        f"Show me {someone_elses.id}",
        [
            tool_call("get_ticket_details", {"ticket_id": someone_elses.id}),
            AIMessage(f"You are not allowed to see {someone_elses.id}."),
        ],
        session_id,
    )
    run_scenario(
        "database-down",
        BrokenRepository(seed),
        user,
        "Show me TCK-0001",
        [tool_call("get_ticket_details", {"ticket_id": "TCK-0001"})],
        session_id,
    )
    run_scenario(
        "endless-loop",
        repo,
        user,
        "What are my tickets?",
        [tool_call("list_my_tickets", {}, f"c{i}") for i in range(20)],
        session_id,
    )

    shutdown_tracing(settings)
    print(
        f"\nDone. In Langfuse, filter the traces by the tag 'bug-lab' ({session_id})."
    )


if __name__ == "__main__":
    main()
