"""Delete old traces from Langfuse: a small retention policy of our own.

Langfuse's automatic retention is not part of the free plan, so this script does the
same job by hand. Without --delete it only lists what it would delete.

--delete needs a Langfuse API key with the "traces:delete" permission. A key without
it can still list the traces; they can then be deleted in the Langfuse UI.

Run it with:  uv run python -m field_copilot.trace_cleanup --days 14
"""

import argparse
from datetime import UTC, datetime, timedelta
from itertools import batched

from langfuse import Langfuse
from langfuse.api import AccessDeniedError

from field_copilot.trace_report import create_api_client

BATCH_SIZE = 1000
"""How many traces Langfuse accepts in one delete request."""

NOT_ALLOWED = (
    "Langfuse refused: this API key does not have the traces:delete permission. "
    "Delete the traces in the Langfuse UI, or use a key that has it."
)


def find_traces(
    client: Langfuse, before: datetime, environment: str | None
) -> dict[str, datetime]:
    """The traces with a step that started before this moment, by id, oldest first."""
    started: dict[str, datetime] = {}
    cursor: str | None = None
    while True:
        page = client.api.observations.get_many(
            fields="core",
            to_start_time=before,
            environment=environment,
            limit=1000,
            cursor=cursor,
        )
        for step in page.data:
            if step.trace_id is not None:
                known = started.get(step.trace_id, step.start_time)
                started[step.trace_id] = min(known, step.start_time)
        cursor = page.meta.cursor
        if cursor is None:
            return dict(sorted(started.items(), key=lambda item: item[1]))


def delete_traces(client: Langfuse, trace_ids: list[str]) -> None:
    """Ask Langfuse to delete these traces, with all their steps and scores."""
    for batch in batched(trace_ids, BATCH_SIZE):
        client.api.trace.delete_multiple(trace_ids=batch)


def positive_days(text: str) -> int:
    days = int(text)
    if days < 1:
        raise ValueError("must be at least 1")
    return days


def local_time(text: str) -> datetime:
    """A moment such as '2026-12-26 14:05', in this computer's time zone."""
    return datetime.fromisoformat(text).astimezone()


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Delete old traces from Langfuse.")
    age = parser.add_mutually_exclusive_group(required=True)
    age.add_argument("--days", type=positive_days, help="older than this many days")
    age.add_argument("--before", type=local_time, help="started before this moment")
    parser.add_argument("--environment", help="only this environment, e.g. docker")
    parser.add_argument("--delete", action="store_true", help="really delete them")
    return parser.parse_args(arguments)


def main() -> None:
    args = parse_arguments()
    before = args.before or datetime.now(UTC) - timedelta(days=args.days)
    client = create_api_client()

    traces = find_traces(client, before, args.environment)
    for trace_id, started in traces.items():
        print(f"{started.astimezone():%Y-%m-%d %H:%M}  {trace_id}")
    print(f"\n{len(traces)} traces before {before.astimezone():%Y-%m-%d %H:%M}.")

    if not traces:
        return
    if not args.delete:
        print("Nothing was deleted. Add --delete to delete them for good.")
        return
    try:
        delete_traces(client, list(traces))
    except AccessDeniedError as error:
        raise SystemExit(NOT_ALLOWED) from error
    print("Langfuse accepted the request. The traces disappear within minutes.")


if __name__ == "__main__":
    main()
