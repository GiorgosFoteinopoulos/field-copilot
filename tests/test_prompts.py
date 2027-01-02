from field_copilot.models import Role, Technician
from field_copilot.prompts import PROCEDURE_RULES, assistant_prompt

USER = Technician(id="T-04", name="Anna Petrou", role=Role.DISPATCHER, region="Attica")


def test_prompt_names_the_user_and_role() -> None:
    prompt = assistant_prompt(USER, with_procedures=False)

    assert prompt.startswith("You assist Anna Petrou, a dispatcher.")
    assert PROCEDURE_RULES not in prompt


def test_prompt_says_what_to_do_with_a_vague_question() -> None:
    assert "too vague" in assistant_prompt(USER, with_procedures=False)


def test_prompt_adds_the_procedure_rules_when_available() -> None:
    assert assistant_prompt(USER, with_procedures=True).endswith(PROCEDURE_RULES)
