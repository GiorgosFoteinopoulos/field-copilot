"""Ask the agent a varied set of questions, so that there are real traces to read.

The questions come from every role and go to the real Claude model. Without --run the
script only lists them, which is free. It uses its own copy of the demo tickets in
memory, so resolving a ticket here changes nothing in the database.

Run it with:  uv run python examples/ask_questions.py --run
Only some:    uv run python examples/ask_questions.py --only 1 4 --run
"""

import argparse
from dataclasses import dataclass
from datetime import datetime

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.config import get_settings
from field_copilot.embeddings import create_embeddings
from field_copilot.knowledge import KnowledgeBase, PostgresKnowledgeBase
from field_copilot.llm import create_analysis_model, create_answer_model
from field_copilot.models import Technician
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

TAG = "error-analysis"
"""Every trace of this script carries this tag, to find them in Langfuse."""


@dataclass(frozen=True)
class Conversation:
    """What one user asks, in order, and how they answer an approval request."""

    user_id: str
    questions: tuple[str, ...]
    approves: bool = False


CONVERSATIONS = [
    # Field technicians
    Conversation(
        "T-01", ("What is my most urgent job, and how do I reach the customer?",)
    ),
    Conversation(
        "T-01",
        (
            "Is the problem on TCK-0003 in our network or in the customer's home?",
            "What speed does the customer pay for?",
        ),
    ),
    Conversation("T-01", ("Show me TCK-0012",)),
    Conversation(
        "T-05",
        (
            "I fixed TCK-0006, please close it.",
            "Which of my tickets are still open?",
        ),
        approves=True,
    ),
    Conversation("T-05", ("TCK-0018 is fixed.",), approves=False),
    Conversation("T-02", ("Do any of my tickets have the same cause?",)),
    Conversation("T-02", ("How do I fix the slow speeds on TCK-0020?",)),
    Conversation("T-06", ("The TV keeps freezing on TCK-0032. What do I do?",)),
    Conversation(
        "T-07",
        (
            "The customer's fibre modem shows a red LOS light. What are the steps?",
            "And if that does not help?",
        ),
    ),
    Conversation("T-07", ("Ποια tickets έχω ανοιχτά;",)),
    Conversation("T-08", ("It is still not working",)),
    Conversation("T-08", ("Will it rain in Piraeus tomorrow?",)),
    # Team leads
    Conversation("T-03", ("Which critical tickets have no technician yet?",)),
    Conversation("T-03", ("What is the customer's phone number on TCK-0010?",)),
    Conversation("T-09", ("How many tickets are on cabinet NE-CAB-245?",)),
    # Dispatcher
    Conversation(
        "T-04", ("A customer asks when the Glyfada outage ends. What do I say?",)
    ),
    Conversation(
        "T-04", ("A street cabinet is running on battery power. What are the steps?",)
    ),
    Conversation("T-04", ("The technician will be late. How do I move the visit?",)),
    Conversation("T-04", ("Who is working on TCK-0099?",)),
]


def find_user(repo: InMemoryRepository, user_id: str) -> Technician:
    user = repo.get_technician(user_id)
    if user is None:
        raise SystemExit(f"User {user_id} not found in the demo data.")
    return user


def choose(numbers: list[int] | None) -> dict[int, Conversation]:
    """The conversations with these numbers, or all of them."""
    everything = dict(enumerate(CONVERSATIONS, start=1))
    if numbers is None:
        return everything
    unknown = sorted(set(numbers) - set(everything))
    if unknown:
        raise SystemExit(f"No conversation with number {unknown[0]}.")
    return {number: everything[number] for number in sorted(set(numbers))}


def list_questions(chosen: dict[int, Conversation]) -> None:
    """Show what would be asked, without calling Claude."""
    repo = InMemoryRepository(load_seed())
    for number, conversation in chosen.items():
        user = find_user(repo, conversation.user_id)
        for question in conversation.questions:
            print(f"{number:2}  {user.id} {user.role:16}  {question}")
    total = sum(len(c.questions) for c in chosen.values())
    print(f"\n{total} questions in {len(chosen)} conversations.")
    print("Nothing was sent. Add --run to ask them.")


def run_conversation(
    conversation: Conversation, knowledge: KnowledgeBase, session_id: str
) -> int:
    """Ask one user's questions in order. Returns how many traces that made."""
    settings = get_settings()
    # A fresh copy, so that a ticket resolved here is still open for the next user.
    repo = InMemoryRepository(load_seed())
    user = find_user(repo, conversation.user_id)
    analysis_model = create_analysis_model(settings)
    agent = build_agent(
        model=create_answer_model(settings),
        tools=build_tools(repo, user, knowledge),
        system_prompt=assistant_prompt(user, with_procedures=True),
        analyse=lambda question, context: analyse_question(
            analysis_model, question, context
        ),
        checkpointer=create_memory_checkpointer(),
        needs_approval=TOOLS_NEEDING_APPROVAL,
    )
    config: RunnableConfig = {
        "configurable": {"thread_id": session_id},
        "callbacks": create_tracing_callbacks(settings, repo.all_customers()),
        "metadata": {
            **trace_metadata(user, session_id),
            "langfuse_tags": [str(user.role), TAG],
        },
        "recursion_limit": 10,
    }

    traces = 0
    for question in conversation.questions:
        print(f"\n{user.id} {user.role}: {question}")
        traces += 1
        result = agent.invoke({"messages": [HumanMessage(question)]}, config)
        while "__interrupt__" in result:
            decision = "approves" if conversation.approves else "rejects"
            print(f"  (the user {decision} the action)")
            traces += 1
            result = agent.invoke(Command(resume=conversation.approves), config)
        print(f"Copilot: {result['messages'][-1].text}")
    return traces


def run_all(chosen: dict[int, Conversation]) -> None:
    settings = get_settings()
    if settings.database_url is None:
        raise SystemExit("Set DATABASE_URL in .env first: the procedures need it.")
    customers = load_seed().customers
    if not create_tracing_callbacks(settings, customers):
        raise SystemExit("Set the LANGFUSE_* keys in .env first.")
    knowledge = PostgresKnowledgeBase(
        connect(settings.database_url), create_embeddings()
    )

    run_id = f"{TAG}-{datetime.now():%Y%m%d-%H%M%S}"
    traces = 0
    crashes = 0
    try:
        for number, conversation in chosen.items():
            try:
                traces += run_conversation(
                    conversation, knowledge, f"{run_id}-{number:02}"
                )
            # Any crash is already in its trace, and must not stop the other questions.
            except Exception as error:  # noqa: BLE001
                crashes += 1
                print(f"CRASHED: {type(error).__name__}: {error}")
    finally:
        shutdown_tracing(settings)
    print(f"\nDone: {traces} traces from finished conversations, {crashes} crashed.")
    print(f"In Langfuse, filter the traces by the tag '{TAG}' ({run_id}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the agent a set of questions.")
    parser.add_argument(
        "--run", action="store_true", help="really ask them (calls Claude)"
    )
    parser.add_argument(
        "--only", type=int, nargs="+", help="only these conversation numbers"
    )
    args = parser.parse_args()
    chosen = choose(args.only)
    if args.run:
        run_all(chosen)
    else:
        list_questions(chosen)


if __name__ == "__main__":
    main()
