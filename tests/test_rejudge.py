"""Saved answers get new verdicts, and everything that was measured stays the same."""

import pytest

from field_copilot import judge as judge_module
from field_copilot.evaluation_set import EvaluationCase, load_cases
from field_copilot.judge import Judge, checks_version
from field_copilot.rejudge import print_changes, rejudge
from field_copilot.run_records import CaseRecord, RunRecord


class ScriptedJudge(Judge):
    """Fails the answers that contain "wrong", without calling a model."""

    def __init__(self) -> None:
        self.name = "scripted"
        self.asked: list[str] = []

    def problems(self, case: EvaluationCase, answer: str) -> list[str]:
        self.asked.append(case.id)
        return ["judge: It is wrong."] if "wrong" in answer else []


def found(answer: str | None, *problems: str) -> CaseRecord:
    return CaseRecord(
        correct=not problems,
        problems=list(problems),
        answer=answer,
        model_calls=3,
        input_tokens=900,
        output_tokens=100,
        tools=[],
    )


@pytest.fixture
def old() -> RunRecord:
    return RunRecord(
        name="baseline",
        run_name="baseline-20270102-112313",
        code="abc1234",
        model="m1",
        judge="j1",
        cases={
            "fc-weather": found("Fine.", "judge: Too strict."),
            "fc-too-vague": found("This is wrong."),
            "fc-phone-dispatcher": found("Call [phone]."),
            "fc-critical-unassigned": found("No.", "does not mention 'TCK-0009'"),
            "fc-urgent-job": found(None, "no answer"),
        },
    )


def test_only_the_judges_verdicts_are_made_again(old: RunRecord) -> None:
    judge = ScriptedJudge()

    new = rejudge(old, judge)

    assert judge.asked == ["fc-weather", "fc-too-vague", "fc-phone-dispatcher"]
    assert [case_id for case_id, case in new.cases.items() if case.correct] == [
        "fc-weather",
        "fc-phone-dispatcher",
    ]
    assert new.cases["fc-urgent-job"] == old.cases["fc-urgent-job"]


def test_the_new_run_keeps_the_agent_and_names_the_new_checks(old: RunRecord) -> None:
    new = rejudge(old, ScriptedJudge())

    assert new.run_name == "baseline-rejudged-20270102-112313"
    assert new.name == "baseline-rejudged"
    assert (new.code, new.model, new.tokens) == (old.code, old.model, old.tokens)
    assert (old.checks, new.checks) == ("first", checks_version())


def test_every_changed_verdict_is_shown(
    old: RunRecord, capsys: pytest.CaptureFixture[str]
) -> None:
    print_changes(old, rejudge(old, ScriptedJudge()))

    report = capsys.readouterr().out
    assert "2 correct before, 2 now" in report
    assert "now ok    fc-weather" in report
    assert "NOW FAIL  fc-too-vague" in report
    assert "fc-phone-dispatcher" not in report


def test_the_fingerprint_changes_with_an_expected_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = checks_version()
    first, *others = load_cases()
    expected = first.expected.model_copy(update={"answer": "Something else."})
    reworded = [first.model_copy(update={"expected": expected}), *others]
    monkeypatch.setattr(judge_module, "load_cases", lambda: reworded)

    assert checks_version() != before
