"""Report how many model and tool calls each traced question used, from Langfuse.

Reads recent observations through Langfuse's API, groups them by trace, and flags
traces that used more model calls than their kind of question should need, called
the same tool twice with the same input, or crashed. A tool that reports a failure
to the model, such as "access denied", is counted but is not a problem by itself.

Run it with:  uv run python -m field_copilot.trace_report --hours 24
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from langfuse import Langfuse
from langfuse.api.commons.types.observation_v2 import ObservationV2

from field_copilot.config import get_settings
from field_copilot.token_usage import TokenUsage, read_usage, unknown_keys

DEFAULT_BUDGET = 3
"""Model calls a question should need: the analysis, choosing a tool, the answer."""

BUDGET_BY_INTENT = {"other": 2}
"""Questions that usually need no tool: the analysis and the answer."""


@dataclass
class TraceSummary:
    """What one traced question cost, in calls, tokens, money and time."""

    trace_id: str
    started: datetime
    intent: str = "unknown"
    model_calls: int = 0
    tool_calls: list[tuple[str, str]] = field(default_factory=list)
    tokens: TokenUsage = field(default_factory=TokenUsage)
    uncounted: set[str] = field(default_factory=set)
    cost: float = 0.0
    seconds: float = 0.0
    crashed: bool = False
    tool_errors: int = 0
    step_errors: int = 0

    @property
    def budget(self) -> int:
        return BUDGET_BY_INTENT.get(self.intent, DEFAULT_BUDGET)

    @property
    def repeated_tools(self) -> list[str]:
        """Tools called more than once with exactly the same input."""
        counts = Counter(self.tool_calls)
        return sorted({name for (name, _), n in counts.items() if n > 1})

    @property
    def problems(self) -> list[str]:
        found = []
        if self.model_calls > self.budget:
            found.append(f"{self.model_calls} model calls (budget {self.budget})")
        if self.repeated_tools:
            found.append("repeated: " + ", ".join(self.repeated_tools))
        if self.crashed:
            found.append("crashed")
        elif self.step_errors:
            found.append(f"{self.step_errors} step error(s)")
        return found


def intent_of(output: object) -> str:
    """The intent the understand step decided, read from its recorded output."""
    try:
        return json.loads(str(output))["analysis"]["intent"]
    except (ValueError, KeyError, TypeError):
        return "unknown"


def summarise(observations: Iterable[ObservationV2]) -> list[TraceSummary]:
    """One summary per trace, newest first."""
    by_trace: dict[str, list[ObservationV2]] = defaultdict(list)
    for observation in observations:
        if observation.trace_id is not None:
            by_trace[observation.trace_id].append(observation)

    summaries = []
    for trace_id, steps in by_trace.items():
        summary = TraceSummary(
            trace_id=trace_id, started=min(step.start_time for step in steps)
        )
        for step in steps:
            if step.name == "understand":
                summary.intent = intent_of(step.output)
            if step.is_root_observation:
                summary.seconds = step.latency or 0.0
                summary.crashed = step.level == "ERROR"
            elif step.level == "ERROR":
                if step.type == "TOOL":
                    summary.tool_errors += 1
                else:
                    summary.step_errors += 1
            if step.type == "GENERATION":
                summary.model_calls += 1
                summary.tokens += read_usage(step.usage_details)
                summary.uncounted |= unknown_keys(step.usage_details)
                summary.cost += step.total_cost or 0.0
            elif step.type == "TOOL":
                summary.tool_calls.append((step.name or "?", str(step.input)))
        summaries.append(summary)
    return sorted(summaries, key=lambda s: s.started, reverse=True)


def percentile(values: Sequence[float], percent: int) -> float:
    """The value that this percentage of the values do not exceed (nearest rank)."""
    ordered = sorted(values)
    rank = math.ceil(len(ordered) * percent / 100)
    return ordered[max(rank, 1) - 1]


def fetch_observations(
    client: Langfuse, since: datetime, environment: str | None
) -> list[ObservationV2]:
    """Every observation since the given time, page by page."""
    observations: list[ObservationV2] = []
    cursor: str | None = None
    while True:
        page = client.api.observations.get_many(
            fields="basic,io,usage,metrics",
            from_start_time=since,
            environment=environment,
            limit=1000,
            cursor=cursor,
        )
        observations.extend(page.data)
        cursor = page.meta.cursor
        if cursor is None:
            return observations


def create_api_client() -> Langfuse:
    """A client that only talks to Langfuse's API and records no traces itself."""
    settings = get_settings()
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        raise SystemExit("Set the LANGFUSE_* keys in .env first.")
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        tracing_enabled=False,
    )


def print_report(summaries: list[TraceSummary]) -> None:
    print(
        f"{'started':16}  {'intent':15} {'model':>5} {'tools':>5} {'t.err':>5} "
        f"{'in tok':>7} {'c.read':>7} {'c.write':>7} {'out tok':>7} "
        f"{'cost $':>9} {'sec':>5}  problems"
    )
    for s in summaries:
        print(
            f"{s.started.astimezone():%Y-%m-%d %H:%M}  {s.intent:15} {s.model_calls:5} "
            f"{len(s.tool_calls):5} {s.tool_errors:5} "
            f"{s.tokens.input:7} {s.tokens.cache_read:7} "
            f"{s.tokens.cache_write:7} {s.tokens.output:7} "
            f"{s.cost:9.5f} {s.seconds:5.1f}  {'; '.join(s.problems)}"
        )
    flagged = [s for s in summaries if s.problems]
    print(f"\n{len(summaries)} traces, {len(flagged)} with problems.")
    if flagged:
        print("Open the flagged ones in Langfuse (Filters > Trace ID):")
        for s in flagged:
            print(f"  {s.trace_id}  {'; '.join(s.problems)}")
    uncounted = {name for s in summaries for name in s.uncounted}
    if uncounted:
        print("\nWarning: token kinds this report does not count yet:")
        print(f"  {', '.join(sorted(uncounted))}")


def print_totals(summaries: list[TraceSummary]) -> None:
    """The typical question, the heavy question, and how much the cache helped."""
    # The bug lab's scripted model uses no tokens and would pull the numbers down.
    real = [s for s in summaries if s.tokens.input]
    if not real:
        return
    rows: list[tuple[str, list[float], str]] = [
        ("in tok", [s.tokens.input for s in real], ".0f"),
        ("out tok", [s.tokens.output for s in real], ".0f"),
        ("cost $", [s.cost for s in real], ".5f"),
        ("sec", [s.seconds for s in real], ".1f"),
    ]
    print(f"\nPer trace, from {len(real)} traces with tokens:")
    print(f"  {'':8} {'p50':>9} {'p95':>9}")
    for label, values, style in rows:
        p50, p95 = percentile(values, 50), percentile(values, 95)
        print(f"  {label:8} {p50:9{style}} {p95:9{style}}")

    tokens = sum((s.tokens for s in real), start=TokenUsage())
    print(f"Input read from the cache: {tokens.cached_share:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report model and tool calls per traced question."
    )
    parser.add_argument("--hours", type=float, default=24, help="how far back")
    parser.add_argument("--environment", help="only this environment, e.g. docker")
    args = parser.parse_args()

    client = create_api_client()
    since = datetime.now(UTC) - timedelta(hours=args.hours)
    summaries = summarise(fetch_observations(client, since, args.environment))
    print_report(summaries)
    print_totals(summaries)


if __name__ == "__main__":
    main()
