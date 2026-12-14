"""Repair procedures: Markdown documents split into chunks the agent can search."""

from pathlib import Path

from pydantic import Field

from field_copilot.models import FrozenModel, Role

PROCEDURES_DIR = Path(__file__).resolve().parent / "data" / "procedures"


class Section(FrozenModel):
    heading: str = Field(min_length=1)
    text: str = Field(min_length=1)


class Procedure(FrozenModel):
    id: str
    title: str = Field(min_length=1)
    roles: frozenset[Role] = Field(min_length=1)
    sections: list[Section] = Field(min_length=1)


class Chunk(FrozenModel):
    """One section of a procedure: the unit we store and search."""

    procedure_id: str
    title: str
    section: str
    content: str
    roles: frozenset[Role]

    @property
    def text_to_embed(self) -> str:
        """The section's text with the procedure title and heading in front of it."""
        return f"{self.title}: {self.section}\n{self.content}"


def parse_roles(procedure_id: str, header_lines: list[str]) -> frozenset[Role]:
    """Find the 'Roles: a, b' line and turn it into a set of roles."""
    for line in header_lines:
        key, _, value = line.partition(":")
        if key.strip().lower() == "roles":
            return frozenset(Role(name.strip()) for name in value.split(","))
    raise ValueError(f"{procedure_id}: missing a 'Roles:' line")


def parse_section(raw: str) -> Section:
    """Split '## Heading' text into the heading and the text below it."""
    heading, _, text = raw.partition("\n")
    return Section(heading=heading.strip(), text=text.strip())


def parse_procedure(procedure_id: str, text: str) -> Procedure:
    """Read one procedure written in our Markdown format."""
    header, *raw_sections = text.strip().split("\n##")
    title_line, *header_lines = header.splitlines()
    if not title_line.startswith("# "):
        raise ValueError(f"{procedure_id}: the first line must be '#Title'")
    return Procedure(
        id=procedure_id,
        title=title_line.removeprefix("# ").strip(),
        roles=parse_roles(procedure_id, header_lines),
        sections=[parse_section(raw) for raw in raw_sections],
    )


def load_procedures(folder: Path = PROCEDURES_DIR) -> list[Procedure]:
    """Read every .md file in the folder. The file name becomes the procedure id."""
    return [
        parse_procedure(path.stem, path.read_text(encoding="utf-8"))
        for path in sorted(folder.glob("*.md"))
    ]


def chunk_procedure(procedure: Procedure) -> list[Chunk]:
    """One chunk per section, each carrying the procedure's title and roles."""
    return [
        Chunk(
            procedure_id=procedure.id,
            title=procedure.title,
            section=section.heading,
            content=section.text,
            roles=procedure.roles,
        )
        for section in procedure.sections
    ]
