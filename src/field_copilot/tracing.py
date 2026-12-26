"""Tracing: every agent run recorded in Langfuse, when Langfuse keys are configured."""

import subprocess
from collections.abc import Iterable
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langfuse import Langfuse, get_client, is_default_export_span
from langfuse.langchain import CallbackHandler
from langfuse.types import TraceContext
from langgraph.errors import GraphBubbleUp
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter

from field_copilot.config import Settings
from field_copilot.masking import Masker
from field_copilot.models import Customer, Technician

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


class MaskingCallbackHandler(CallbackHandler):
    """Langfuse's LangChain handler, with personal data removed from error messages.

    Langfuse also stores an error's text as the span's status, and the span masking
    cannot change a status. So the text is masked here, before the span gets it.
    """

    def __init__(
        self, masker: Masker, public_key: str, trace_context: TraceContext | None
    ) -> None:
        super().__init__(public_key=public_key, trace_context=trace_context)
        self._masker = masker

    def _mask_error(self, error: BaseException) -> BaseException:
        """The same error, or a stand-in with a masked text if it had personal data."""
        if isinstance(error, GraphBubbleUp):
            return error  # a pause for approval, not a failure
        text = str(error)
        masked = self._masker.mask_text(text)
        return error if masked == text else RuntimeError(masked)

    def on_chain_error(self, error: BaseException, **kwargs: Any) -> None:
        super().on_chain_error(self._mask_error(error), **kwargs)

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        super().on_tool_error(self._mask_error(error), **kwargs)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        super().on_llm_error(self._mask_error(error), **kwargs)

    def on_retriever_error(self, error: BaseException, **kwargs: Any) -> None:
        super().on_retriever_error(self._mask_error(error), **kwargs)

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        """An expected failure ends normally, with its error text as the output."""
        if isinstance(output, ToolMessage) and output.status == "error":
            masked = self._masker.mask_text(output.text)
            output = output.model_copy(update={"content": masked})
        super().on_tool_end(output, **kwargs)


class Tracing:
    """Langfuse for this application: handlers for runs, and scores on traces."""

    def __init__(self, public_key: str, masker: Masker) -> None:
        self._public_key = public_key
        self._masker = masker

    def new_trace_id(self) -> str:
        """A fresh id, so a run's trace can be found again later (for feedback)."""
        return Langfuse.create_trace_id()

    def callbacks(self, trace_id: str | None = None) -> list[BaseCallbackHandler]:
        """Handlers for one run. With a trace id, the run is recorded under it."""
        context: TraceContext | None = None
        if trace_id is not None:
            context = {"trace_id": trace_id}
        handlers: list[BaseCallbackHandler] = [
            MaskingCallbackHandler(self._masker, self._public_key, context)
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
            comment=None if comment is None else self._masker.mask_text(comment),
            metadata={"user_id": user.id},
        )

    def shutdown(self) -> None:
        """Send the traces and scores still waiting in memory."""
        get_client(public_key=self._public_key).shutdown()


def create_tracing(
    settings: Settings,
    customers: Iterable[Customer],
    span_exporter: SpanExporter | None = None,
) -> Tracing | None:
    """Connect to Langfuse, or return None when no Langfuse keys are configured.

    The names and addresses of these customers are masked in every trace. Langfuse
    keeps the first client created for a public key, so the first call must already
    receive all of them.
    span_exporter replaces sending to the Langfuse server; the tests use it.
    """
    public_key = settings.langfuse_public_key
    secret_key = settings.langfuse_secret_key
    if public_key is None or secret_key is None:
        return None
    masker = Masker(customers)
    Langfuse(
        public_key=public_key,
        secret_key=secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        environment=settings.environment,
        release=settings.release or settings.git_commit or detect_release(),
        span_exporter=span_exporter,
        should_export_span=should_export_span,
        mask_otel_spans=masker.mask_spans,
    )
    return Tracing(public_key, masker)


def create_tracing_callbacks(
    settings: Settings,
    customers: Iterable[Customer],
    span_exporter: SpanExporter | None = None,
) -> list[BaseCallbackHandler]:
    """Handlers for scripts: each run becomes its own trace. None without keys."""
    tracing = create_tracing(settings, customers, span_exporter)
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
