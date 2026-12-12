from field_copilot.understanding import Intent, QuestionAnalysis


def test_ticket_id_is_optional() -> None:
    analysis = QuestionAnalysis(intent=Intent.MY_TICKETS, needs_clarification=False)
    assert analysis.ticket_id is None


def test_schema_sent_to_the_model_contains_descriptions() -> None:
    schema = QuestionAnalysis.model_json_schema()

    assert (
        schema["description"] == "How the assistant understood a technician's question."
    )
    assert "ticket_id" in schema["properties"]
    assert set(schema["required"]) == {"intent", "needs_clarification"}
