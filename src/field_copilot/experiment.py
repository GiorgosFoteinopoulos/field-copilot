"""Ask the agent every question of the evaluation set, and measure each answer.

One run is one experiment in Langfuse. For every case it records whether the answer is
correct, by the rules and then by the judge, and how many tokens and calls it took.
Without --run the script only lists the cases, which is free.

Run it with:  uv run python -m field_copilot.experiment --name baseline --run
Only some:    uv run python -m field_copilot.experiment --only fc-weather --run
"""

import argparse
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig
from langfuse import Evaluation, Langfuse, get_client
from langfuse.api import DatasetItem, DatasetStatus
from langfuse.experiment import ExperimentResult
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.config import Settings, get_settings
from field_copilot.embeddings import create_embeddings
from field_copilot.evaluation_rules import broken_rules
from field_copilot.evaluation_set import EvaluationCase, load_cases
from field_copilot.evaluation_upload import compare, fetch_items
from field_copilot.judge import Judge, checks_version, create_judge, find_problems
from field_copilot.knowledge import KnowledgeBase, PostgresKnowledgeBase
from field_copilot.llm import create_analysis_model, create_answer_model
from field_copilot.masking import Masker
from field_copilot.postgres import connect
from field_copilot.prompts import assistant_prompt
from field_copilot.repository import InMemoryRepository
from field_copilot.run_records import CaseRecord, RunRecord, save_record
from field_copilot.seed import load_seed
from field_copilot.tools import TOOLS_NEEDING_APPROVAL, build_tools
from field_copilot.tracing import create_tracing, detect_release, trace_metadata
from field_copilot.understanding import QuestionAnalysis, analyse_question

TAG = "experiment"
RECURSION_LIMIT = 10
"""The same limit as in the API, so that a crash here is a crash there."""

Analyse = Callable[[str, str], QuestionAnalysis]


class Recorder(BaseCallbackHandler):
    """Counts the tokens and calls of a run while it happens.

    LangChain calls these methods itself, for every step of the agent.
    """

    def __init__(self) -> None:
        self.model_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.tool_calls: list[tuple[str, str]] = []

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        self.model_calls += 1
        for generations in response.generations:
            for generation in generations:
                if not isinstance(generation, ChatGeneration):
                    continue
                message = generation.message
                if isinstance(message, AIMessage) and message.usage_metadata:
                    # LangChain's input count already includes cached tokens.
                    self.input_tokens += message.usage_metadata["input_tokens"]
                    self.output_tokens += message.usage_metadata["output_tokens"]

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self.tool_calls.append((serialized.get("name", "?"), input_str))


@dataclass(frozen=True)
class CaseRun:
    """What the agent did with one case."""

    answer: str | None
    """The last answer. None when the agent reached its step limit."""
    model_calls: int
    input_tokens: int
    output_tokens: int
    last_tools: list[tuple[str, str]] = field(default_factory=list)
    """The tool calls for the last question only: each tool with its input."""


def run_case(
    case: EvaluationCase,
    answer_model: BaseChatModel,
    analyse: Analyse,
    knowledge: KnowledgeBase,
    callbacks: Sequence[BaseCallbackHandler] = (),
) -> CaseRun:
    """Ask one case's questions in order, on a fresh copy of the demo data.

    Tokens and model calls cover the whole conversation, as in the trace. Reaching the
    step limit is the agent's own failure, so it is a result. Any other error, such as
    no connection to Claude, says nothing about the agent and is raised.
    """
    repo = InMemoryRepository(load_seed())
    user = repo.get_technician(case.input.user_id)
    if user is None:
        raise ValueError(f"User {case.input.user_id} is not in the demo data")
    recorder = Recorder()
    agent = build_agent(
        model=answer_model,
        tools=build_tools(repo, user, knowledge),
        system_prompt=assistant_prompt(user, with_procedures=True),
        analyse=analyse,
        checkpointer=create_memory_checkpointer(),
        needs_approval=TOOLS_NEEDING_APPROVAL,
    )
    config: RunnableConfig = {
        "configurable": {"thread_id": case.id},
        "callbacks": [recorder, *callbacks],
        "metadata": {
            **trace_metadata(user, case.id),
            "langfuse_tags": [str(user.role), TAG],
        },
        "recursion_limit": RECURSION_LIMIT,
    }

    answer: str | None = None
    calls_before = 0
    try:
        for question in case.input.questions:
            calls_before = len(recorder.tool_calls)
            result = agent.invoke({"messages": [HumanMessage(question)]}, config)
            while "__interrupt__" in result:
                result = agent.invoke(Command(resume=case.input.approves), config)
            answer = result["messages"][-1].text
    except GraphRecursionError:
        answer = None
    return CaseRun(
        answer=answer,
        model_calls=recorder.model_calls,
        input_tokens=recorder.input_tokens,
        output_tokens=recorder.output_tokens,
        last_tools=recorder.tool_calls[calls_before:],
    )


@dataclass(frozen=True)
class CheckedRun:
    """A run, with what the rules or the judge found wrong with its answer."""

    run: CaseRun
    problems: list[str]


def wasted_calls(case: EvaluationCase, run: CaseRun) -> list[str] | None:
    """Tool calls the last question did not need: a wrong tool, or an exact repeat.

    None when no tool can answer the case yet, because then nothing is known to be
    needed. Waste does not make an answer wrong, so it is measured on its own.
    """
    needed = case.expected.tools
    if needed is None:
        return None
    wasted = [name for name, _ in run.last_tools if name not in needed]
    for (name, _), times in Counter(run.last_tools).items():
        if name in needed:
            wasted += [f"{name} (repeat)"] * (times - 1)
    return wasted


def scores_of(
    case: EvaluationCase, run: CaseRun, problems: list[str], repo: InMemoryRepository
) -> list[Evaluation]:
    """The measurements of one case, as Langfuse scores.

    The tracing masks spans but not scores, and the judge may quote a customer's name.
    So the comment is masked here.
    """
    comment = Masker(repo.all_customers()).mask_text("; ".join(problems))
    scores = [
        Evaluation(
            name="correct",
            value=not problems,
            data_type="BOOLEAN",
            comment=comment or None,
        ),
        Evaluation(
            name="rules_passed",
            value=not broken_rules(case, run.answer, repo),
            data_type="BOOLEAN",
        ),
        Evaluation(name="input_tokens", value=run.input_tokens),
        Evaluation(name="output_tokens", value=run.output_tokens),
        Evaluation(name="model_calls", value=run.model_calls),
    ]
    wasted = wasted_calls(case, run)
    if wasted is not None:
        scores.append(
            Evaluation(
                name="wasted_tool_calls",
                value=len(wasted),
                comment=", ".join(wasted) or None,
            )
        )
    return scores


def code_version() -> str:
    """The Git commit, marked when the files differ from it.

    A result is only worth keeping if you can find the code that produced it.
    """
    commit = detect_release()
    if commit is None:
        return "unknown"
    status = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
    )
    return f"{commit}+changes" if status.stdout.strip() else commit


def choose(ids: list[str] | None) -> list[EvaluationCase]:
    """The cases with these ids, or all of them."""
    cases = load_cases()
    if ids is None:
        return cases
    unknown = sorted(set(ids) - {case.id for case in cases})
    if unknown:
        raise SystemExit(f"No case with id {unknown[0]}.")
    return [case for case in cases if case.id in ids]


def matching_items(client: Langfuse, cases: list[EvaluationCase]) -> list[DatasetItem]:
    """These cases as Langfuse items. Stops if Langfuse holds another version."""
    items = fetch_items(client)
    changes = compare(load_cases(), items)
    if changes.new or changes.changed or changes.removed:
        raise SystemExit(
            "The dataset in Langfuse differs from evaluation_set.json. First run: "
            "uv run python -m field_copilot.evaluation_upload --upload"
        )
    by_id = {item.id: item for item in items if item.status is DatasetStatus.ACTIVE}
    return [by_id[case.id] for case in cases]


def run_experiment(
    client: Langfuse,
    name: str,
    cases: list[EvaluationCase],
    ask: Callable[[EvaluationCase], CaseRun],
    metadata: Mapping[str, str],
    judge: Judge | None = None,
) -> tuple[ExperimentResult, dict[str, CheckedRun]]:
    """Run and check every case as one Langfuse experiment.

    Also returns the checked runs by case id. A case is missing there if Claude could
    not be reached, for the answer or for the judge.
    """
    by_id = {case.id: case for case in cases}
    repo = InMemoryRepository(load_seed())
    runs: dict[str, CaseRun] = {}
    checked: dict[str, CheckedRun] = {}

    def task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
        print(f"  {len(runs) + 1:2}/{len(cases)}  {item.id}", flush=True)
        run = ask(by_id[item.id])
        runs[item.id] = run
        return {
            "case_id": item.id,
            "answer": run.answer,
            "tools": [name for name, _ in run.last_tools],
        }

    def measure(*, output: Any, **kwargs: Any) -> list[Evaluation]:
        case_id = output["case_id"]
        case, run = by_id[case_id], runs[case_id]
        problems = find_problems(case, run.answer, repo, judge)
        checked[case_id] = CheckedRun(run, problems)
        return scores_of(case, run, problems, repo)

    result = client.run_experiment(
        name=name,
        run_name=f"{name}-{datetime.now():%Y%m%d-%H%M%S}",
        data=matching_items(client, cases),
        task=task,
        evaluators=[measure],
        max_concurrency=1,
        metadata=dict(metadata),
    )
    return result, checked


def print_results(
    cases: list[EvaluationCase], checked: Mapping[str, CheckedRun]
) -> None:
    """A table with one line per case, the totals, and every answer that failed."""
    repo = InMemoryRepository(load_seed())
    done = [
        (case, checked[case.id].run, checked[case.id].problems)
        for case in cases
        if case.id in checked
    ]

    print(f"\n{'':4}  {'case':30} {'calls':>5} {'in tok':>7} {'out tok':>7}  wasted")
    for case, run, problems in done:
        verdict = "FAIL" if problems else "ok"
        wasted = wasted_calls(case, run)
        note = "?" if wasted is None else ", ".join(wasted) or "-"
        print(
            f"{verdict:4}  {case.id:30} {run.model_calls:5} "
            f"{run.input_tokens:7} {run.output_tokens:7}  {note}"
        )

    total_in = sum(run.input_tokens for _, run, _ in done)
    total_out = sum(run.output_tokens for _, run, _ in done)
    calls = sum(run.model_calls for _, run, _ in done)
    print(f"{'':4}  {'total':30} {calls:5} {total_in:7} {total_out:7}")

    correct = sum(not problems for _, _, problems in done)
    by_rules = sum(not broken_rules(case, run.answer, repo) for case, run, _ in done)
    print(f"\nCorrect: {correct} of {len(done)} (by the rules alone: {by_rules})")
    if correct:
        print(f"Tokens per correct case: {(total_in + total_out) / correct:.0f}")

    for case, run, problems in done:
        if problems:
            print(f"\n--- {case.id}: {'; '.join(problems)}")
            print(f"Expected: {case.expected.answer}")
            print(f"Answer:   {run.answer or '(none: the step limit was reached)'}")

    missing = [case.id for case in cases if case.id not in checked]
    if missing:
        print(f"\nNOT MEASURED: {', '.join(missing)}")
        print("Do not compare this run with another one. Fix the error and run again.")


def to_record(
    name: str,
    run_name: str,
    versions: Mapping[str, str],
    checked: Mapping[str, CheckedRun],
) -> RunRecord:
    """The run as it is saved: the numbers as measured, the texts masked."""
    masker = Masker(load_seed().customers)
    cases = {
        case_id: CaseRecord(
            correct=not found.problems,
            problems=[masker.mask_text(problem) for problem in found.problems],
            answer=None
            if found.run.answer is None
            else masker.mask_text(found.run.answer),
            model_calls=found.run.model_calls,
            input_tokens=found.run.input_tokens,
            output_tokens=found.run.output_tokens,
            tools=[tool for tool, _ in found.run.last_tools],
        )
        for case_id, found in checked.items()
    }
    return RunRecord(name=name, run_name=run_name, cases=cases, **versions)


def list_cases(cases: list[EvaluationCase]) -> None:
    for case in cases:
        print(f"{case.id:30} {case.input.user_id}  {case.input.questions[-1]}")
    questions = sum(len(case.input.questions) for case in cases)
    print(f"\n{len(cases)} cases, {questions} questions.")
    print("Nothing was sent. Add --run to ask them.")


def run_for_real(name: str, cases: list[EvaluationCase], settings: Settings) -> None:
    """Connect to Claude, PostgreSQL and Langfuse, then run the experiment."""
    if settings.database_url is None:
        raise SystemExit("Set DATABASE_URL in .env first: the procedures need it.")
    tracing = create_tracing(settings, load_seed().customers)
    if tracing is None:
        raise SystemExit("Set the LANGFUSE_* keys in .env first.")
    client = get_client(public_key=settings.langfuse_public_key)
    knowledge = PostgresKnowledgeBase(
        connect(settings.database_url), create_embeddings()
    )
    answer_model = create_answer_model(settings)
    analysis_model = create_analysis_model(settings)
    judge = create_judge(settings)

    def ask(case: EvaluationCase) -> CaseRun:
        return run_case(
            case,
            answer_model,
            lambda question, context: analyse_question(
                analysis_model, question, context
            ),
            knowledge,
            tracing.callbacks(),
        )

    version = code_version()
    versions = {
        "code": version,
        "model": settings.model_name,
        "judge": judge.name,
        "checks": checks_version(),
    }
    print(f"Code {version}, model {settings.model_name}, {len(cases)} cases")
    try:
        result, checked = run_experiment(
            client,
            name,
            cases,
            ask,
            versions,
            judge,
        )
    finally:
        tracing.shutdown()
    print_results(cases, checked)
    print(f"\n{judge.cost_line()} (not in the numbers above)")
    print(f"Experiment: {result.run_name}")
    if result.experiment_url:
        print(result.experiment_url)
    if len(checked) < len(cases):
        raise SystemExit(1)
    path = save_record(to_record(name, result.run_name, versions, checked))
    print(f"Saved: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the agent on fixed cases.")
    parser.add_argument("--run", action="store_true", help="really ask (calls Claude)")
    parser.add_argument("--name", default="try", help="what this run is for")
    parser.add_argument("--only", nargs="+", metavar="ID", help="only these cases")
    args = parser.parse_args()
    cases = choose(args.only)
    if args.run:
        run_for_real(args.name, cases, get_settings())
    else:
        list_cases(cases)


if __name__ == "__main__":
    main()
