"""Decide if a change to the agent is a real saving, by the rule fixed before the test.

Both versions need three runs, checked against the same text. The change is rejected if
it makes answers worse, and it is not proven if chance could explain the saving.

Run it with:  uv run python -m field_copilot.compare baseline-rejudged no-analysis
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

from field_copilot.run_records import CaseRecord, RunRecord, load_records
from field_copilot.spread import check_same_agent, span

RUNS = 3
"""The rule counts right answers out of three, so each version needs exactly three."""

PRICES = {"claude-haiku-5-5": (0.10, 0.50)}
"""Dollars for a million input and a million output tokens, for prompts up to 100,000."""


@dataclass(frozen=True)
class Check:
    """One line of the rule, with the numbers that decide it."""

    text: str
    passed: bool


def cost(record: RunRecord) -> float:
    """What the agent's tokens of one run cost, in dollars."""
    if record.model not in PRICES:
        raise SystemExit(f"Add the price of {record.model} to PRICES first.")
    price_in, price_out = PRICES[record.model]
    cases = record.cases.values()
    tokens_in = sum(case.input_tokens for case in cases)
    tokens_out = sum(case.output_tokens for case in cases)
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def check_comparable(old: Sequence[RunRecord], new: Sequence[RunRecord]) -> None:
    """Stop unless both versions have three runs with the same cases and checks."""
    for records in (old, new):
        check_same_agent(records)
        if len(records) != RUNS:
            raise SystemExit(
                f"'{records[0].name}' has {len(records)} runs. The rule needs {RUNS}."
            )
    first, second = old[0], new[0]
    if set(first.cases) != set(second.cases):
        raise SystemExit("The two versions were not asked the same cases.")
    if (first.judge, first.checks) != (second.judge, second.checks):
        raise SystemExit(
            "The answers of the two versions were checked against different text: "
            f"judge {first.judge}, checks {first.checks} and "
            f"judge {second.judge}, checks {second.checks}."
        )


def times_correct(records: Sequence[RunRecord], case_id: str) -> int:
    return sum(record.cases[case_id].correct for record in records)


def fallen(
    old: Sequence[RunRecord], new: Sequence[RunRecord], times: Sequence[int]
) -> list[str]:
    """Cases that were always right before and are right only this many times now."""
    return [
        case_id
        for case_id in old[0].cases
        if times_correct(old, case_id) == RUNS and times_correct(new, case_id) in times
    ]


def saving_checks(old: Sequence[RunRecord], new: Sequence[RunRecord]) -> list[Check]:
    """Is it cheaper than chance can explain? Every new run must beat every old one."""
    old_tokens, new_tokens = min(r.tokens for r in old), max(r.tokens for r in new)
    old_cost, new_cost = min(map(cost, old)), max(map(cost, new))
    return [
        Check(
            f"every total is below {old_tokens} tokens (highest: {new_tokens})",
            new_tokens < old_tokens,
        ),
        Check(
            f"every run costs less than ${old_cost:.4f} (highest: ${new_cost:.4f})",
            new_cost < old_cost,
        ),
    ]


def quality_checks(old: Sequence[RunRecord], new: Sequence[RunRecord]) -> list[Check]:
    """Are the answers still as good?"""
    floor, lowest = min(r.correct for r in old), min(r.correct for r in new)
    worse = fallen(old, new, (0, 1))
    return [
        Check(
            f"every run has at least {floor} of {len(old[0].cases)} correct "
            f"(lowest: {lowest})",
            lowest >= floor,
        ),
        Check(
            f"no case falls from 3/3 to 1/3 or 0/3 ({', '.join(worse) or 'none'})",
            not worse,
        ),
    ]


def verdict(old: Sequence[RunRecord], new: Sequence[RunRecord]) -> str:
    """Quality first: a cheaper agent with worse answers is not a saving."""
    if not all(check.passed for check in quality_checks(old, new)):
        return "REJECTED: the answers got worse."
    if not all(check.passed for check in saving_checks(old, new)):
        return "NOT PROVEN: chance could explain this difference."
    to_read = fallen(old, new, (2,))
    if to_read:
        return (
            "READ FIRST: cheaper, but these cases fell from 3/3 to 2/3. Read the "
            f"failed answers before you decide:\n  uv run python -m "
            f"field_copilot.spread {new[0].name} --answers {' '.join(to_read)}"
        )
    return "REAL SAVING: cheaper than chance can explain, and the answers held."


def average(records: Sequence[RunRecord], case_id: str) -> float:
    return mean(record.cases[case_id].tokens for record in records)


def print_cases(old: Sequence[RunRecord], new: Sequence[RunRecord]) -> None:
    """Every case, the largest saving in tokens first."""

    def saved(case_id: str) -> float:
        return average(old, case_id) - average(new, case_id)

    def calls(records: Sequence[RunRecord], case_id: str) -> str:
        found: list[CaseRecord] = [record.cases[case_id] for record in records]
        return span([case.model_calls for case in found])

    print(f"{'case':30} {'correct':>11} {'calls':>12} {'average tokens':>15} change")
    for case_id in sorted(old[0].cases, key=saved, reverse=True):
        before, after = average(old, case_id), average(new, case_id)
        right = f"{times_correct(old, case_id)}/3 > {times_correct(new, case_id)}/3"
        called = f"{calls(old, case_id)} > {calls(new, case_id)}"
        change = (after - before) / before if before else 0.0
        print(
            f"{case_id:30} {right:>11} {called:>12} "
            f"{f'{before:.0f} > {after:.0f}':>15} {change:+6.0%}"
        )


def print_comparison(old: Sequence[RunRecord], new: Sequence[RunRecord]) -> None:
    for label, records in (("Old", old), ("New", new)):
        first = records[0]
        print(f"{label}: '{first.name}', code {first.code}, {first.model}")
    print()
    print_cases(old, new)

    before, after = mean(r.tokens for r in old), mean(r.tokens for r in new)
    cost_before, cost_after = mean(map(cost, old)), mean(map(cost, new))
    print(
        f"\nAverage run: {before:.0f} > {after:.0f} tokens "
        f"({(after - before) / before:+.1%}), ${cost_before:.4f} > ${cost_after:.4f} "
        f"({(cost_after - cost_before) / cost_before:+.1%})\n"
    )
    for number, check in enumerate(
        saving_checks(old, new) + quality_checks(old, new), start=1
    ):
        print(f"{number}. {'yes' if check.passed else 'NO':3}  {check.text}")
    print(f"\n{verdict(old, new)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two versions of the agent.")
    parser.add_argument("old", help="the --name of the baseline runs")
    parser.add_argument("new", help="the --name of the runs with the change")
    args = parser.parse_args()
    old, new = load_records(args.old), load_records(args.new)
    check_comparable(old, new)
    print_comparison(old, new)


if __name__ == "__main__":
    main()
