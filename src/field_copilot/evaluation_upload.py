"""Make the dataset in Langfuse equal to the evaluation set in this repository.

The file in Git is the original and Langfuse holds a copy, so change a case in the file
and never in the Langfuse UI. Only differences are sent, because Langfuse makes a new
dataset version for every item it receives. Without --upload the script only lists them.

Run it with:  uv run python -m field_copilot.evaluation_upload
"""

import argparse
from dataclasses import dataclass
from typing import Any

from langfuse import Langfuse
from langfuse.api import AccessDeniedError, DatasetItem, DatasetStatus, NotFoundError

from field_copilot.evaluation_set import EvaluationCase, load_cases
from field_copilot.trace_report import create_api_client

DATASET_NAME = "field-copilot-questions"

NOT_ALLOWED = (
    "Langfuse refused: this API key may not change datasets. A key's permissions "
    "cannot be changed later, so create a new key with the Developer permissions."
)


@dataclass(frozen=True)
class Changes:
    """What must be sent to make the dataset equal to the file."""

    new: list[EvaluationCase]
    changed: list[EvaluationCase]
    removed: list[DatasetItem]
    unchanged: int


def item_content(case: EvaluationCase) -> dict[str, Any]:
    """The case as the three parts of a Langfuse dataset item."""
    return {
        "input": case.input.model_dump(mode="json", exclude_defaults=True),
        "expected_output": case.expected.model_dump(mode="json", exclude_defaults=True),
        "metadata": {"kind": str(case.kind), "intent": str(case.intent)},
    }


def is_same(case: EvaluationCase, item: DatasetItem) -> bool:
    stored = {
        "input": item.input,
        "expected_output": item.expected_output,
        "metadata": item.metadata,
    }
    return item.status is DatasetStatus.ACTIVE and stored == item_content(case)


def fetch_items(client: Langfuse) -> list[DatasetItem]:
    """The items now in Langfuse. None if the dataset does not exist yet."""
    try:
        client.api.datasets.get(DATASET_NAME)
    except NotFoundError:
        return []
    return list(client.get_dataset(DATASET_NAME).items)


def compare(cases: list[EvaluationCase], items: list[DatasetItem]) -> Changes:
    """Match cases and items by id."""
    stored = {item.id: item for item in items}
    ids = {case.id for case in cases}
    changed = [c for c in cases if c.id in stored and not is_same(c, stored[c.id])]
    new = [c for c in cases if c.id not in stored]
    return Changes(
        new=new,
        changed=changed,
        removed=[
            item
            for item in items
            if item.id not in ids and item.status is DatasetStatus.ACTIVE
        ],
        unchanged=len(cases) - len(new) - len(changed),
    )


def upload(client: Langfuse, changes: Changes) -> None:
    """Send the differences. A removed case is archived, so old results keep it."""
    client.create_dataset(
        name=DATASET_NAME,
        description="Copy of evaluation_set.json in the field-copilot repository.",
    )
    for case in [*changes.new, *changes.changed]:
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=case.id,
            status=DatasetStatus.ACTIVE,
            **item_content(case),
        )
    for item in changes.removed:
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=item.id,
            status=DatasetStatus.ARCHIVED,
            input=item.input,
            expected_output=item.expected_output,
            metadata=item.metadata,
        )


def print_changes(changes: Changes) -> None:
    for case in changes.new:
        print(f"  new      {case.id}")
    for case in changes.changed:
        print(f"  changed  {case.id}")
    for item in changes.removed:
        print(f"  archive  {item.id}")
    print(
        f"{len(changes.new)} new, {len(changes.changed)} changed, "
        f"{len(changes.removed)} to archive, {changes.unchanged} unchanged."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy the evaluation set to Langfuse.")
    parser.add_argument("--upload", action="store_true", help="really send the changes")
    args = parser.parse_args()

    client = create_api_client()
    try:
        changes = compare(load_cases(), fetch_items(client))
        print_changes(changes)
        if not (changes.new or changes.changed or changes.removed):
            print("Langfuse already has this version. Nothing to send.")
            return
        if not args.upload:
            print("Nothing was sent. Add --upload to send the changes.")
            return
        upload(client, changes)
    except AccessDeniedError as error:
        raise SystemExit(NOT_ALLOWED) from error
    print(f"Sent to the dataset '{DATASET_NAME}'.")


if __name__ == "__main__":
    main()
