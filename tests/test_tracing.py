import uuid

from fakes import FakeToolModel
from langchain_core.messages import AIMessage, HumanMessage
from langfuse import get_client
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import SecretStr

from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.api import thread_config
from field_copilot.config import Settings
from field_copilot.repository import InMemoryRepository
from field_copilot.tools import build_tools
from field_copilot.tracing import create_tracing_callbacks
from field_copilot.understanding import Intent, QuestionAnalysis

CLEAR = QuestionAnalysis(intent=Intent.OTHER, needs_clarification=False)


def settings_with_keys(public_key: str | None, secret_key: str | None) -> Settings:
    return Settings(
        anthropic_api_key=SecretStr("sk-ant-test"),
        langfuse_public_key=public_key,
        langfuse_secret_key=None if secret_key is None else SecretStr(secret_key),
    )


def test_no_keys_means_no_tracing() -> None:
    assert create_tracing_callbacks(settings_with_keys(None, None)) == []
    assert create_tracing_callbacks(settings_with_keys("pk-lf-only", None)) == []


def test_a_run_is_traced_with_its_session_user_and_role(
    repo: InMemoryRepository,
) -> None:
    public_key = f"pk-lf-{uuid.uuid4()}"
    exporter = InMemorySpanExporter()
    callbacks = create_tracing_callbacks(
        settings_with_keys(public_key, "sk-lf-test"), span_exporter=exporter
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
