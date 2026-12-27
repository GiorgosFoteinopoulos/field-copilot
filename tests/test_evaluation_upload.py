"""Only differences between the file and the Langfuse dataset are sent."""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

import pytest
from langfuse.api import AccessDeniedError, DatasetItem, DatasetStatus, NotFoundError

from field_copilot import evaluation_upload
from field_copilot.evaluation_set import EvaluationCase, load_cases
from field_copilot.evaluation_upload import (
    DATASET_NAME,
    compare,
    fetch_items,
    item_content,
    upload,
)

NOW = datetime(2026, 12, 27, tzinfo=UTC)


def stored(case: EvaluationCase, **changes: Any) -> DatasetItem:
    """This case as an item that Langfuse returns."""
    values: dict[str, Any] = {
        "id": case.id,
        "status": DatasetStatus.ACTIVE,
        "dataset_id": "d1",
        "dataset_name": DATASET_NAME,
        "created_at": NOW,
        "updated_at": NOW,
        "media_references": [],
        **item_content(case),
        **changes,
    }
    return DatasetItem(**values)


def test_an_item_can_be_read_back_as_a_case() -> None:
    for case in load_cases():
        content = item_content(case)
        again = EvaluationCase.model_validate(
            {
                "id": case.id,
                **content["metadata"],
                "input": content["input"],
                "expected": content["expected_output"],
            }
        )
        assert again == case


def test_a_missing_dataset_has_no_items() -> None:
    client = MagicMock()
    client.api.datasets.get.side_effect = NotFoundError(body={})

    assert fetch_items(client) == []


def test_differences_are_found_by_id() -> None:
    same, edited, archived, new, removed, long_gone = load_cases()[:6]

    changes = compare(
        [same, edited, archived, new],
        [
            stored(same),
            stored(edited, expected_output={"answer": "An older answer."}),
            stored(archived, status=DatasetStatus.ARCHIVED),
            stored(removed),
            stored(long_gone, status=DatasetStatus.ARCHIVED),
        ],
    )

    assert changes.new == [new]
    assert changes.changed == [edited, archived]
    assert [item.id for item in changes.removed] == [removed.id]
    assert changes.unchanged == 1


def test_a_removed_case_is_archived_with_its_content() -> None:
    client = MagicMock()
    removed = stored(load_cases()[0])

    upload(client, compare([], [removed]))

    sent = client.create_dataset_item.call_args.kwargs
    assert sent["id"] == removed.id
    assert sent["status"] is DatasetStatus.ARCHIVED
    assert sent["input"] == removed.input


@pytest.mark.parametrize(
    ("arguments", "already_there", "sent"),
    [([], False, 0), (["--upload"], False, 25), (["--upload"], True, 0)],
)
def test_only_the_upload_flag_sends_and_only_changes(
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    already_there: bool,
    sent: int,
) -> None:
    client = MagicMock()
    client.get_dataset.return_value.items = (
        [stored(case) for case in load_cases()] if already_there else []
    )
    monkeypatch.setattr("sys.argv", ["evaluation_upload", *arguments])
    monkeypatch.setattr(evaluation_upload, "create_api_client", lambda: client)

    evaluation_upload.main()

    assert client.create_dataset_item.call_count == sent


def test_a_key_without_the_permission_gets_a_clear_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = MagicMock()
    client.get_dataset.return_value.items = []
    client.create_dataset.side_effect = AccessDeniedError(body={})
    monkeypatch.setattr("sys.argv", ["evaluation_upload", "--upload"])
    monkeypatch.setattr(evaluation_upload, "create_api_client", lambda: client)

    with pytest.raises(SystemExit, match="Developer"):
        evaluation_upload.main()
