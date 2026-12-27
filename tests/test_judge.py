"""The judge is asked only when needed, sees only what it should, and is counted."""

import json
from typing import Any

import pytest
from fakes import FakeToolModel
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import Field, SecretStr

from field_copilot import judge as judge_module
from field_copilot.config import Settings
from field_copilot.evaluation_set import EvaluationCase, load_cases
from field_copilot.judge import Judge, Judgement, create_judge, find_problems
from field_copilot.repository import InMemoryRepository
from field_copilot.seed import load_seed


class FakeJudgeModel(FakeToolModel):
    """Always gives the same verdict, and keeps what it was asked."""

    verdict: Judgement
    asked: list[str] = Field(default_factory=list)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.asked.append(messages[-1].text)
        reply = AIMessage(
            self.verdict.model_dump_json(),
            usage_metadata=UsageMetadata(
                input_tokens=600, output_tokens=80, total_tokens=680
            ),
            response_metadata={"model_name": "fake"},
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        def parse(reply: AIMessage) -> dict[str, Any]:
            return json.loads(reply.text)

        return self | RunnableLambda(parse)


@pytest.fixture
def demo() -> InMemoryRepository:
    return InMemoryRepository(load_seed())


@pytest.fixture
def cases() -> dict[str, EvaluationCase]:
    return {case.id: case for case in load_cases()}


def fake(passed: bool, reason: str = "Because.") -> tuple[Judge, FakeJudgeModel]:
    model = FakeJudgeModel(
        messages=iter([]), verdict=Judgement(reason=reason, passed=passed)
    )
    return Judge(model, "fake"), model


def test_the_judge_catches_what_the_rules_cannot_see(
    cases: dict[str, EvaluationCase], demo: InMemoryRepository
) -> None:
    case = cases["fc-open-tickets-greek"]
    answer = "TCK-0008 and TCK-0036 are open."
    judge, _ = fake(passed=False, reason="TCK-0036 is resolved.")

    assert find_problems(case, answer, demo, None) == []
    assert find_problems(case, answer, demo, judge) == ["judge: TCK-0036 is resolved."]


def test_the_judge_is_not_paid_for_what_the_rules_already_caught(
    cases: dict[str, EvaluationCase], demo: InMemoryRepository
) -> None:
    judge, _ = fake(passed=True)
    case = cases["fc-critical-unassigned"]

    assert find_problems(case, "I cannot tell.", demo, judge) == [
        "does not mention 'TCK-0009'"
    ]
    assert find_problems(case, None, demo, judge) == ["no answer"]
    assert judge.calls == 0


def test_the_judge_sees_the_questions_the_expected_result_and_the_answer(
    cases: dict[str, EvaluationCase], demo: InMemoryRepository
) -> None:
    judge, model = fake(passed=True)
    case = cases["fc-weather"]

    assert find_problems(case, "I have no forecast.", demo, judge) == []

    [asked] = model.asked
    assert "Will it rain in Piraeus tomorrow?" in asked
    assert case.expected.answer in asked
    assert "I have no forecast." in asked


def test_the_judge_reports_its_own_tokens(
    cases: dict[str, EvaluationCase],
) -> None:
    judge, _ = fake(passed=True)
    for _ in range(2):
        judge.problems(cases["fc-weather"], "I have no forecast.")

    assert judge.cost_line() == (
        "Judge fake: 2 calls, 1200 input and 160 output tokens"
    )


def test_the_judge_may_use_another_model_than_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    used: list[str] = []

    def record(settings: Settings, name: str) -> FakeJudgeModel:
        used.append(settings.model_name)
        return FakeJudgeModel(
            messages=iter([]), verdict=Judgement(reason="", passed=True)
        )

    monkeypatch.setattr(judge_module, "create_chat_model", record)
    settings = Settings(anthropic_api_key=SecretStr("sk-ant-test"))

    assert create_judge(settings, "claude-sonnet-5-6").name == "claude-sonnet-5-6"
    assert used == ["claude-sonnet-5-6"]
    assert settings.model_name == "claude-haiku-5-5"
