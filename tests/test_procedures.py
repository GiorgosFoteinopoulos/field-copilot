import pytest
from pydantic import ValidationError

from field_copilot.models import Role
from field_copilot.procedures import (
    chunk_procedure,
    load_procedures,
    parse_procedure,
)

EXAMPLE = """
# Example procedure

Roles: field_technician, team_lead

## When to use

When the example happens.

## Steps

1. First step.
2. Second step.
"""


def test_parse_reads_title_roles_and_sections() -> None:
    procedure = parse_procedure("example", EXAMPLE)

    assert procedure.id == "example"
    assert procedure.title == "Example procedure"
    assert procedure.roles == {Role.FIELD_TECHNICIAN, Role.TEAM_LEAD}
    assert [s.heading for s in procedure.sections] == ["When to use", "Steps"]
    assert procedure.sections[1].text == "1. First step.\n2. Second step."


def test_parse_rejects_a_missing_title() -> None:
    with pytest.raises(ValueError, match="first line"):
        parse_procedure("bad", "Roles: dispatcher\n\n## Steps\n\nDo it.")


def test_parse_rejects_a_missing_roles_line() -> None:
    with pytest.raises(ValueError, match="Roles"):
        parse_procedure("bad", "# Title\n\n## Steps\n\nDo it.")


def test_parse_rejects_an_unknown_role() -> None:
    with pytest.raises(ValueError, match="'manager'"):
        parse_procedure("bad", "# Title\nRoles: manager\n\n## Steps\n\nDo it.")


def test_parse_rejects_an_empty_section() -> None:
    with pytest.raises(ValidationError):
        parse_procedure("bad", "# Title\nRoles: dispatcher\n\n## Steps\n")


def test_chunks_carry_the_procedure_context() -> None:
    chunks = chunk_procedure(parse_procedure("example", EXAMPLE))

    assert len(chunks) == 2
    assert chunks[1].roles == {Role.FIELD_TECHNICIAN, Role.TEAM_LEAD}
    assert chunks[1].text_to_embed == (
        "Example procedure: Steps\n1. First step.\n2. Second step."
    )


def test_all_shipped_procedures_are_valid() -> None:
    procedures = load_procedures()

    assert len(procedures) == 6
    ids = [p.id for p in procedures]
    assert len(set(ids)) == len(ids)
