"""Tracing: every agent run recorded in Langfuse, when Langfuse keys are configured."""

import subprocess
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse, get_client, is_default_export_span
from langfuse.langchain import CallbackHandler
from langfuse.types import TraceContext
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter

from field_copilot.config import Settings
from field_copilot.masking import mask_spans, mask_text
from field_copilot.models import Technician

ANTHROPIC_SDK_SCOPE = "com.anthropic.sdk.python"
FEEDBACK_SCORE = "user-feedback"


def should_export_span(span: ReadableSpan) -> bool:
    """Langfuse's default choice of spans, without the Anthropic SDK's own spans.

    LangChain's handler already records every Claude call. The Anthropic SDK records
    each call a second time, which would count its tokens and cost twice.
    """
    scope = span.instrumentation_scope
    if scope is not None and scope.name == ANTHROPIC_SDK_SCOPE:
        return False
    return is_default_export_span(span)


def detect_release() -> str | None:
    """The current Git commit, such as 3f2b9c1, or None outside a Git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


class Tracing:
    """Langfuse for this application: handlers for runs, and scores on traces."""

    def __init__(self, public_key: str) -> None:
        self._public_key = public_key

    def new_trace_id(self) -> str:
        """A fresh id, so a run's trace can be found again later (for feedback)."""
        return Langfuse.create_trace_id()

    def callbacks(self, trace_id: str | None = None) -> list[BaseCallbackHandler]:
        """Handlers for one run. With a trace id, the run is recorded under it."""
        context: TraceContext | None = None
        if trace_id is not None:
            context = {"trace_id": trace_id}
        handlers: list[BaseCallbackHandler] = [
            CallbackHandler(public_key=self._public_key, trace_context=context)
        ]
        return handlers

    def record_feedback(
        self, trace_id: str, user: Technician, helpful: bool, comment: str | None
    ) -> None:
        """Attach a user's thumbs up or down to the trace of the answer it is about."""
        get_client(public_key=self._public_key).create_score(
            name=FEEDBACK_SCORE,
            value=1 if helpful else 0,
            data_type="BOOLEAN",
            trace_id=trace_id,
            comment=None if comment is None else mask_text(comment),
            metadata={"user_id": user.id},
        )

    def shutdown(self) -> None:
        """Send the traces and scores still waiting in memory."""
        get_client(public_key=self._public_key).shutdown()


def create_tracing(
    settings: Settings, span_exporter: SpanExporter | None = None
) -> Tracing | None:
    """Connect to Langfuse, or return None when no Langfuse keys are configured.

    span_exporter replaces sending to the Langfuse server; the tests use it.
    """
    public_key = settings.langfuse_public_key
    secret_key = settings.langfuse_secret_key
    if public_key is None or secret_key is None:
        return None
    Langfuse(
        public_key=public_key,
        secret_key=secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        environment=settings.environment,
        release=settings.release or detect_release(),
        span_exporter=span_exporter,
        should_export_span=should_export_span,
        mask_otel_spans=mask_spans,
    )
    return Tracing(public_key)


def create_tracing_callbacks(
    settings: Settings, span_exporter: SpanExporter | None = None
) -> list[BaseCallbackHandler]:
    """Handlers for scripts: each run becomes its own trace. None without keys."""
    tracing = create_tracing(settings, span_exporter)
    return [] if tracing is None else tracing.callbacks()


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
