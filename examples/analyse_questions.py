"""Ask Claude to analyse a few technician questions and print the structured result."""

from field_copilot.config import get_settings
from field_copilot.llm import create_chat_model
from field_copilot.understanding import analyse_question

QUESTIONS = [
    "What's wrong with the customer on TCK-0002?",
    "Is the Marousi OLT still degraded?",
    "Which jobs do I have today?",
    "Help",
]


def main() -> None:
    model = create_chat_model(get_settings())
    for question in QUESTIONS:
        analysis = analyse_question(model, question)
        print(f"{question!r}")
        print(f"  -> {analysis}")


if __name__ == "__main__":
    main()
