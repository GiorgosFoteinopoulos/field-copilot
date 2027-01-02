"""Show how much the numbers of identical runs differ, which is chance.

Claude does not answer the same way twice, so the same agent costs a little more or less
each time. A change to the agent is only a saving if it beats that difference.

Run it with:    uv run python -m field_copilot.spread baseline
Read answers:   uv run python -m field_copilot.spread baseline --answers fc-weather
"""

import argparse
import math
from collections.abc import Sequence
from statistics import mean, median, variance

from field_copilot.evaluation_set import load_cases
from field_copilot.run_records import RunRecord, load_records


def check_same_agent(records: Sequence[RunRecord]) -> None:
    """Stop unless the runs differ only by chance: same code, model, checks and cases."""
    if len(records) < 2:
        raise SystemExit(f"Found {len(records)} saved run(s). Chance needs at least 2.")
    versions = {
        (r.code, r.model, r.judge, r.checks, tuple(sorted(r.cases))): r.run_name
        for r in records
    }
    if len(versions) > 1:
        lines = [
            f"  {r.run_name}: code {r.code}, model {r.model}, judge {r.judge}, "
            f"checks {r.checks}, {len(r.cases)} cases"
            for r in records
        ]
        raise SystemExit(
            "These runs did not measure the same thing, so their difference is not "
            "only chance:\n" + "\n".join(lines)
        )
    if records[0].code.endswith("+changes") or records[0].code == "unknown":
        raise SystemExit(
            f"The code of these runs is '{records[0].code}', so nobody can say whether "
            "it was the same. Commit first, then run again."
        )


def swing(values: Sequence[int]) -> float:
    """The distance from the lowest to the highest value, as a share of the middle."""
    return (max(values) - min(values)) / median(values) if median(values) else 0.0


def visible_saving(records: Sequence[RunRecord]) -> float:
    """About the smallest saving that as many runs of a new version could show.

    Three totals alone say little about chance. So this adds up the variance of every
    case, which uses all the measurements, and takes two standard errors of the
    difference between two averages. It assumes that the cases vary independently.
    """
    total_variance = sum(
        variance(record.cases[case_id].tokens for record in records)
        for case_id in records[0].cases
    )
    error = math.sqrt(2 * total_variance / len(records))
    return 2 * error / mean(record.tokens for record in records)


def span(values: Sequence[int]) -> str:
    """One number if all are equal, otherwise the lowest and the highest."""
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}-{high}"


def print_spread(records: Sequence[RunRecord]) -> None:
    """Each case from the least stable to the most stable, then the totals."""
    first = records[0]
    print(f"{len(records)} runs of '{first.name}': code {first.code}, {first.model}\n")

    print(
        f"{'case':30} {'correct':>7} {'calls':>6} {'in tok':>13} {'out tok':>11} swing"
    )
    swings = {
        case_id: swing([r.cases[case_id].tokens for r in records])
        for case_id in first.cases
    }
    for case_id in sorted(swings, key=lambda c: swings[c], reverse=True):
        found = [r.cases[case_id] for r in records]
        correct = f"{sum(c.correct for c in found)}/{len(found)}"
        print(
            f"{case_id:30} {correct:>7} {span([c.model_calls for c in found]):>6} "
            f"{span([c.input_tokens for c in found]):>13} "
            f"{span([c.output_tokens for c in found]):>11} {swings[case_id]:5.0%}"
        )

    print(f"\n{'run':30} {'correct':>7} {'calls':>6} {'in tok':>13} {'out tok':>11}")
    for r in records:
        cases = r.cases.values()
        print(
            f"{r.run_name:30} {f'{r.correct}/{len(cases)}':>7} "
            f"{sum(c.model_calls for c in cases):6} "
            f"{sum(c.input_tokens for c in cases):13} "
            f"{sum(c.output_tokens for c in cases):11}"
        )

    totals = [r.tokens for r in records]
    print(f"\nTotal tokens: {span(totals)}, a swing of {swing(totals):.1%}")
    print(f"Largest swing of one case: {max(swings.values()):.0%}")
    print(f"Savings below about {visible_saving(records):.1%} can be chance.")


def print_answers(records: Sequence[RunRecord], case_ids: Sequence[str]) -> None:
    """Every run's answer to these cases, next to the expected one."""
    cases = {case.id: case for case in load_cases()}
    for case_id in case_ids:
        if case_id not in cases or case_id not in records[0].cases:
            raise SystemExit(f"No case with id {case_id}.")
        print(f"\n=== {case_id}: {cases[case_id].input.questions[-1]}")
        print(f"Expected: {cases[case_id].expected.answer}")
        for record in records:
            found = record.cases[case_id]
            verdict = "; ".join(found.problems) or "ok"
            tools = ", ".join(found.tools) or "no tools"
            print(
                f"\n--- {record.run_name}: {verdict} ({found.tokens} tokens, {tools})"
            )
            print(found.answer or "(none: the step limit was reached)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare runs of the same agent.")
    parser.add_argument("name", help="the --name the runs were started with")
    parser.add_argument("--answers", nargs="+", metavar="ID", help="read these answers")
    args = parser.parse_args()
    records = load_records(args.name)
    check_same_agent(records)
    if args.answers:
        print_answers(records, args.answers)
    else:
        print_spread(records)


if __name__ == "__main__":
    main()
