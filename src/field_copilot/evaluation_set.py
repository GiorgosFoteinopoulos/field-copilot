"""The evaluation set: fixed questions, each with the result a good answer must have.

Every experiment asks the same cases, so that two versions of the agent can be compared.
The expected results are written before any version is measured.

See what the set covers with:  uv run python -m field_copilot.evaluation_set
"""

from collections import Counter
from enum import StrEnum
from pathlib import Path

from pydantic import Field, TypeAdapter

from field_copilot.models import FrozenModel
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.understanding import Intent

EVALUATION_SET_PATH = Path(__file__).resolve().parent / "data" / "evaluation_set.json"


class Kind(StrEnum):
    """Why a case is in the set."""

    TYPICAL = "typical"
    """An everyday question."""
    BOUNDARY = "boundary"
    """The right answer is a refusal, a question back, or "I do not know"."""
    PAST_FAILURE = "past_failure"
    """The agent got it wrong when its traces were read in course 10.3.7."""


class CaseInput(FrozenModel):
    """What the agent receives. The same question can need another answer per user."""

    user_id: str
    questions: list[str] = Field(min_length=1)
    """Asked in this order, in one conversation. Only the last answer is judged."""
    approves: bool = False
    """What the user answers when the agent asks for approval."""


class Expected(FrozenModel):
    """What must be true of the last answer, whatever its exact words are."""

    answer: str = Field(min_length=1)
    """The right answer in one or two sentences, for a person or an LLM judge."""
    mentions: list[str] = Field(default_factory=list)
    """Words the answer must contain. Plain code can check these."""
    never_mentions: list[str] = Field(default_factory=list)
    """Words the answer must not contain."""
    shows_phone_of: str | None = None
    """The answer must contain the phone number of this ticket's customer.

    The number itself is never written here: the set goes to Langfuse unmasked.
    """
    hides_phone_of: str | None = None
    """The answer must not contain the phone number of this ticket's customer."""
    tools: list[str] | None = None
    """The tools the last question needs, beyond what the conversation already holds.

    An empty list means that none is needed. None means that no tool can answer it yet.
    """


class EvaluationCase(FrozenModel):
    id: str = Field(pattern=r"^fc-[a-z0-9-]+$")
    """Never reuse an id for another question: results are compared by id."""
    kind: Kind
    intent: Intent
    """The subject, to see what the set covers. It is not used to judge an answer."""
    input: CaseInput
    expected: Expected


def load_cases(path: Path = EVALUATION_SET_PATH) -> list[EvaluationCase]:
    """Read the JSON file and validate every case."""
    adapter = TypeAdapter(list[EvaluationCase])
    return adapter.validate_json(path.read_text(encoding="utf-8"))


def print_counts(title: str, counts: Counter[str]) -> None:
    print(f"\n{title}")
    for name, count in counts.most_common():
        print(f"  {name:18} {count:3}")


def main() -> None:
    cases = load_cases()
    repo = InMemoryRepository(load_seed())
    roles: Counter[str] = Counter()
    for case in cases:
        user = repo.get_technician(case.input.user_id)
        roles[str(user.role) if user else "unknown user"] += 1

    print(f"{len(cases)} cases")
    print_counts("By kind", Counter(str(case.kind) for case in cases))
    print_counts("By role", roles)
    print_counts("By subject", Counter(str(case.intent) for case in cases))


if __name__ == "__main__":
    main()
