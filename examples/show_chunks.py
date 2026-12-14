"""Print how the repair procedures are split into chunks."""

from field_copilot.procedures import chunk_procedure, load_procedures

for procedure in load_procedures():
    roles = ", ".join(sorted(procedure.roles))
    print(f"\n{procedure.title}  [{roles}]")
    for chunk in chunk_procedure(procedure):
        print(f"  - {chunk.section}: {len(chunk.content)} characters")
