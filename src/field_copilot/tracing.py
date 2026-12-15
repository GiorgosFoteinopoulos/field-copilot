"""Tracing: every agent run recorded in Langfuse, when Langfuse keys are configured."""

from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler
from opentelemetry.sdk.trace.export import SpanExporter

from field_copilot.config import Settings
from field_copilot.models import Technician


def create_tracing_callbacks(
    settings: Settings, span_exporter: SpanExporter | None = None
) -> list[BaseCallbackHandler]:
    """A Langfuse handler to pass to every run, or no callbacks without keys.

    span_exporter replaces sending to the Langfuse server; the tests use it.
    """
    public_key = settings.langfuse_public_key
    secret_key = settings.langfuse_secret_key
    if public_key is None or secret_key is None:
        return []
    Langfuse(
        public_key=public_key,
        secret_key=secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        span_exporter=span_exporter,
    )
    return [CallbackHandler(public_key=public_key)]


def trace_metadata(user: Technician, session_id: str) -> dict[str, Any]:
    """What Langfuse groups and filters traces by: conversation, user and role."""
    return {
        "langfuse_session_id": session_id,
        "langfuse_user_id": user.id,
        "langfuse_tags": [str(user.role)],
    }


def shutdown_tracing(settings: Settings) -> None:
    """Send the traces still waiting in memory before the program stops."""
    if settings.langfuse_public_key is not None:
        get_client(public_key=settings.langfuse_public_key).shutdown()
