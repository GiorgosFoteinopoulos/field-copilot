"""Each kind of Claude call has its own name in Langfuse."""

import uuid

from fakes import FakeToolModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.tool import tool_call
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import SecretStr

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.api import thread_config
from field_copilot.config import Settings
from field_copilot.llm import (
    ANALYSIS_CALL,
    ANSWER_CALL,
    create_analysis_model,
    create_answer_model,
)
from field_copilot.repository import InMemoryRepository
from field_copilot.tools import build_tools
from field_copilot.tracing import create_tracing
from field_copilot.understanding import analyse_question


def make_settings() -> Settings:
    return Settings(
        anthropic_api_key=SecretStr("sk-ant-test"),
        langfuse_public_key=f"pk-lf-{uuid.uuid4()}",
        langfuse_secret_key=SecretStr("sk-lf-test"),
        environment="test",
        release="abc1234",
    )


def test_the_two_models_have_different_names() -> None:
    settings = make_settings()

    assert create_analysis_model(settings).name == "analyse-question"
    assert create_answer_model(settings).name == "answer-question"


def test_a_trace_shows_which_step_made_each_model_call(
    repo: InMemoryRepository,
) -> None:
    exporter = InMemorySpanExporter()
    tracing = create_tracing(make_settings(), [], span_exporter=exporter)
    assert tracing is not None
    user = repo.get_technician("T-01")
    assert user is not None

    analysis = tool_call(
        name="QuestionAnalysis",
        args={"intent": "other", "needs_clarification": False},
        id="call-1",
    )
    analysis_model = FakeToolModel(
        name=ANALYSIS_CALL, messages=iter([AIMessage("", tool_calls=[analysis])])
    )
    answer_model = FakeToolModel(name=ANSWER_CALL, messages=iter([AIMessage("Hello.")]))
    agent = build_agent(
        model=answer_model,
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
        analyse=lambda question, context: analyse_question(
            analysis_model, question, context
        ),
        checkpointer=create_memory_checkpointer(),
    )

    agent.invoke(
        {"messages": [HumanMessage("Hi")]},
        {**thread_config(user, "c1"), "callbacks": tracing.callbacks()},
    )
    tracing.shutdown()

    generations = [
        span.name
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get("langfuse.observation.type") == "generation"
    ]
    assert generations == ["analyse-question", "answer-question"]
