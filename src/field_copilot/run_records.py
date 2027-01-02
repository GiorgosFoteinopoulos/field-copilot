"""Saved experiment runs: one JSON file per run, so that runs can be compared later.

The files stay on this computer, in results/, which Git ignores. Two reasons: a new file
must not turn the next run's version into "+changes", and answers do not belong in a
public repository. Customer data in the answers is masked as well.
"""

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel

RESULTS = Path("results")


class CaseRecord(BaseModel):
    """What one run measured for one case."""

    correct: bool
    problems: list[str]
    answer: str | None
    """None when the agent reached its step limit."""
    model_calls: int
    input_tokens: int
    output_tokens: int
    tools: list[str]
    """The tools used for the last question."""

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class RunRecord(BaseModel):
    """One complete run, with the version of everything that could change it."""

    name: str
    """What the run is for. Runs with the same name belong together."""
    run_name: str
    """The name in Langfuse, which ends with the date and time."""
    code: str
    model: str
    judge: str
    checks: str = "first"
    """The fingerprint of the evaluation set and the judge's instructions. Runs saved
    before this field existed used the first version."""
    cases: Mapping[str, CaseRecord]

    @property
    def tokens(self) -> int:
        return sum(case.tokens for case in self.cases.values())

    @property
    def correct(self) -> int:
        return sum(case.correct for case in self.cases.values())


def save_record(record: RunRecord, folder: Path = RESULTS) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / f"{record.run_name}.json"
    path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_records(name: str, folder: Path = RESULTS) -> list[RunRecord]:
    """Every saved run with this name, oldest first."""
    records = [
        RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
        for path in folder.glob("*.json")
    ]
    return sorted(
        (record for record in records if record.name == name),
        key=lambda record: record.run_name,
    )
