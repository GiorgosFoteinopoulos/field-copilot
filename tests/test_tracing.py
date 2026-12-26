import subprocess
import uuid

import pytest
from fakes import FakeToolModel
from langchain_core.messages import AIMessage, HumanMessage
from langfuse import get_client
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from pydantic import SecretStr

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.api import thread_config
from field_copilot.config import Settings
from field_copilot.repository import InMemoryRepository
from field_copilot.tools import build_tools
from field_copilot.tracing import (
    ANTHROPIC_SDK_SCOPE,
    create_tracing,
    create_tracing_callbacks,
    detect_release,
    should_export_span,
)
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.OTHER, needs_clarification=False)


def settings_with_keys(public_key: str | None, secret_key: str | None) -> Settings:
    return Settings(
        anthropic_api_key=SecretStr("sk-ant-test"),
        langfuse_public_key=public_key,
        langfuse_secret_key=None if secret_key is None else SecretStr(secret_key),
        environment="test",
        release="abc1234",
    )


def test_no_keys_means_no_tracing() -> None:
    assert create_tracing_callbacks(settings_with_keys(None, None), []) == []
    assert create_tracing_callbacks(settings_with_keys("pk-lf-only", None), []) == []


def test_a_run_is_traced_with_its_session_user_and_role(
    repo: InMemoryRepository,
) -> None:
    public_key = f"pk-lf-{uuid.uuid4()}"
    exporter = InMemorySpanExporter()
    callbacks = create_tracing_callbacks(
        settings_with_keys(public_key, "sk-lf-test"), [], span_exporter=exporter
    )
    user = repo.get_technician("T-01")
    assert user is not None
    agent = build_agent(
        model=FakeToolModel(messages=iter([AIMessage("Hello.")])),
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
        analyse=lambda question, context: CLEAR,
        checkpointer=create_memory_checkpointer(),
    ).with_config({"callbacks": callbacks})

    agent.invoke({"messages": [HumanMessage("Hi")]}, thread_config(user, "c1"))
    get_client(public_key=public_key).shutdown()

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert {"understand", "model"} <= spans.keys()
    root = spans["LangGraph"].attributes or {}
    assert root["session.id"] == "T-01:c1"
    assert root["user.id"] == "T-01"
    assert root["langfuse.trace.tags"] == ("field_technician",)


def make_span(scope_name: str) -> ReadableSpan:
    return ReadableSpan(
        name="anthropic.messages.create",
        attributes={"gen_ai.system": "anthropic"},
        instrumentation_scope=InstrumentationScope(scope_name),
    )


def test_the_anthropic_sdks_own_spans_are_not_exported() -> None:
    assert not should_export_span(make_span(ANTHROPIC_SDK_SCOPE))


def test_other_llm_spans_still_are() -> None:
    assert should_export_span(make_span("some.other.llm.library"))


def test_a_run_gets_the_trace_id_environment_and_release(
    repo: InMemoryRepository,
) -> None:
    public_key = f"pk-lf-{uuid.uuid4()}"
    exporter = InMemorySpanExporter()
    tracing = create_tracing(
        settings_with_keys(public_key, "sk-lf-test"), [], span_exporter=exporter
    )
    assert tracing is not None
    user = repo.get_technician("T-01")
    assert user is not None
    agent = build_agent(
        model=FakeToolModel(messages=iter([AIMessage("Hello.")])),
        tools=build_tools(repo, user),
        system_prompt="Test prompt.",
        analyse=lambda question, context: CLEAR,
        checkpointer=create_memory_checkpointer(),
    )
    trace_id = tracing.new_trace_id()

    agent.invoke(
        {"messages": [HumanMessage("Hi")]},
        {**thread_config(user, "c1"), "callbacks": tracing.callbacks(trace_id)},
    )
    tracing.shutdown()

    spans = exporter.get_finished_spans()
    assert spans
    for span in spans:
        assert span.context is not None
        assert format(span.context.trace_id, "032x") == trace_id
        attributes = span.attributes or {}
        assert attributes["langfuse.environment"] == "test"
        assert attributes["langfuse.release"] == "abc1234"


def test_a_container_uses_the_commit_its_image_was_built_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("field_copilot.tracing.detect_release", lambda: None)
    exporter = InMemorySpanExporter()
    settings = Settings(
        anthropic_api_key=SecretStr("sk-ant-test"),
        langfuse_public_key=f"pk-lf-{uuid.uuid4()}",
        langfuse_secret_key=SecretStr("sk-lf-test"),
        release="",  # what an empty RELEASE= line in .env gives
        git_commit="c0ffee1",
    )
    tracing = create_tracing(settings, [], span_exporter=exporter)
    assert tracing is not None

    model = FakeToolModel(messages=iter([AIMessage("Hello.")]))
    model.invoke("Hi", {"callbacks": tracing.callbacks()})
    tracing.shutdown()

    [span] = exporter.get_finished_spans()
    assert (span.attributes or {})["langfuse.release"] == "c0ffee1"


def test_no_git_means_no_release(monkeypatch: pytest.MonkeyPatch) -> None:
    def git_missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", git_missing)

    assert detect_release() is None


@pytest.mark.parametrize("name", ["langfuse-prod", "Production", "my env"])
def test_invalid_environment_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="environment"):
        Settings(anthropic_api_key=SecretStr("sk-ant-test"), environment=name)
