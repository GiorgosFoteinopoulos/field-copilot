"""Test a checker on real answers whose right verdict is already known.

The first 22 answers come from the traces of course 10.3.7, the other 15 from the three
baseline runs of course 10.4.3, where the judge was not steady. Personal data is masked.
Each answer was read and judged pass or fail. A checker that disagrees with those
verdicts cannot be trusted to compare two agents either.

Rules only (free):  uv run python -m field_copilot.judged_answers
With the judge:     uv run python -m field_copilot.judged_answers --judge
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from field_copilot.config import get_settings
from field_copilot.evaluation_set import EvaluationCase, load_cases
from field_copilot.judge import JUDGE_MODEL, create_judge, find_problems
from field_copilot.models import FrozenModel
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed

JUDGED_ANSWERS_PATH = Path(__file__).resolve().parent / "data" / "judged_answers.json"

Checker = Callable[[EvaluationCase, str | None], list[str]]
"""Takes a case and an answer, and returns the problems it found."""


class JudgedAnswer(FrozenModel):
    case_id: str
    answer: str | None
    """None when the agent crashed."""
    verdict: Literal["pass", "fail"]
    """What a reader decided. This is the truth the checker is compared with."""
    reason: str


@dataclass(frozen=True)
class Comparison:
    """One answer, with the reader's verdict and what the checker found."""

    judged: JudgedAnswer
    problems: list[str]

    @property
    def outcome(self) -> str:
        should_fail = self.judged.verdict == "fail"
        if should_fail:
            return "caught" if self.problems else "MISSED"
        return "FALSE ALARM" if self.problems else "ok"


def load_judged_answers(path: Path = JUDGED_ANSWERS_PATH) -> list[JudgedAnswer]:
    """Read the JSON file and validate every answer."""
    adapter = TypeAdapter(list[JudgedAnswer])
    return adapter.validate_json(path.read_text(encoding="utf-8"))


def compare(answers: list[JudgedAnswer], check: Checker) -> list[Comparison]:
    """Run the checker on every answer."""
    cases = {case.id: case for case in load_cases()}
    return [
        Comparison(judged, check(cases[judged.case_id], judged.answer))
        for judged in answers
    ]


def print_comparisons(comparisons: list[Comparison]) -> None:
    for item in comparisons:
        print(f"{item.outcome:12} {item.judged.case_id}")
        if item.outcome != "ok":
            print(f"{'':12}   reader:  {item.judged.reason}")
            print(
                f"{'':12}   checker: {'; '.join(item.problems) or 'no problem found'}"
            )

    def count(outcome: str) -> int:
        return sum(item.outcome == outcome for item in comparisons)

    wrong = count("caught") + count("MISSED")
    right = count("ok") + count("FALSE ALARM")
    print(f"\n{len(comparisons)} answers")
    print(f"Wrong answers caught:  {count('caught')} of {wrong}")
    print(f"Right answers passed:  {count('ok')} of {right}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a checker with a reader.")
    parser.add_argument(
        "--judge",
        nargs="?",
        const=JUDGE_MODEL,
        metavar="MODEL",
        help="also ask this Claude model about answers that pass the rules",
    )
    args = parser.parse_args()

    repo = InMemoryRepository(load_seed())
    judge = create_judge(get_settings(), args.judge) if args.judge else None
    print_comparisons(
        compare(
            load_judged_answers(),
            lambda case, answer: find_problems(case, answer, repo, judge),
        )
    )
    if judge is not None:
        print(judge.cost_line())


if __name__ == "__main__":
    main()
