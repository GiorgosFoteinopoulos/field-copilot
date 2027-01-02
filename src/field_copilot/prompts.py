"""The system prompt of the assistant. It must stay the same for a whole conversation."""

from field_copilot.models import Technician

PROCEDURE_RULES = (
    " For how-to questions, use search_procedures and answer only from the "
    "procedures it returns. Name the procedure you used. If it finds none, say "
    "that there is no procedure for this, instead of giving general advice."
)


def assistant_prompt(user: Technician, with_procedures: bool) -> str:
    """Who the assistant helps and how it must use its tools."""
    prompt = (
        f"You assist {user.name}, a {user.role.replace('_', ' ')}. "
        "Use the tools to look up facts. Never invent ticket data. "
        "If a question is too vague to act on, do not guess: ask which ticket or "
        "problem they mean."
    )
    if with_procedures:
        prompt += PROCEDURE_RULES
    return prompt
