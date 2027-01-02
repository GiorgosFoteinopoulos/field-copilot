"""Judge the saved answers of earlier runs again, after the expected answers changed.

The agent is not asked again, so its answers and tokens stay as they were measured and
only the verdicts can change. The result is saved as new runs, named "<name>-rejudged".

Only the judge runs again. The rules would need the real phone numbers, which are masked
in the saved answers, so an answer that broke a rule keeps that verdict. If you change a
rule of a case, measure the agent again instead.

Run it with:  uv run python -m field_copilot.rejudge baseline
"""

import argparse

from field_copilot.config import get_settings
from field_copilot.evaluation_set import EvaluationCase, load_cases
from field_copilot.judge import Judge, checks_version, create_judge
from field_copilot.run_records import CaseRecord, RunRecord, load_records, save_record


def rejudge_case(case: EvaluationCase, found: CaseRecord, judge: Judge) -> CaseRecord:
    """The same answer and tokens, with a new verdict unless a rule was broken."""
    broke_a_rule = any(not text.startswith("judge:") for text in found.problems)
    if broke_a_rule or found.answer is None:
        return found
    problems = judge.problems(case, found.answer)
    return found.model_copy(update={"correct": not problems, "problems": problems})


def rejudge(record: RunRecord, judge: Judge) -> RunRecord:
    """A copy of this run, judged with the expected answers of today."""
    cases = {case.id: case for case in load_cases()}
    name = f"{record.name}-rejudged"
    return record.model_copy(
        update={
            "name": name,
            "run_name": name + record.run_name.removeprefix(record.name),
            "judge": judge.name,
            "checks": checks_version(),
            "cases": {
                case_id: rejudge_case(cases[case_id], found, judge)
                for case_id, found in record.cases.items()
            },
        }
    )


def print_changes(old: RunRecord, new: RunRecord) -> None:
    """Every verdict that is different now, and the new number of correct answers."""
    print(f"\n{old.run_name}: {old.correct} correct before, {new.correct} now")
    for case_id, before in old.cases.items():
        after = new.cases[case_id]
        if before.correct != after.correct:
            print(f"  {'now ok' if after.correct else 'NOW FAIL':8}  {case_id}")
            for problem in before.problems + after.problems:
                print(f"            {problem}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge saved answers again.")
    parser.add_argument("name", help="the --name the runs were started with")
    args = parser.parse_args()
    records = load_records(args.name)
    if not records:
        raise SystemExit(f"No saved runs with the name '{args.name}'.")
    judge = create_judge(get_settings())
    for record in records:
        new = rejudge(record, judge)
        save_record(new)
        print_changes(record, new)
    print(f"\n{judge.cost_line()}")
    print(f"Saved as '{args.name}-rejudged'.")


if __name__ == "__main__":
    main()
