"""Send one question to Claude and print the answer."""

from langchain_core.messages import HumanMessage, SystemMessage

from field_copilot.config import get_settings
from field_copilot.llm import create_chat_model


def main() -> None:
    model = create_chat_model(get_settings())

    messages = [
        SystemMessage("You help telecom field technicians. Answer in two sentences."),
        HumanMessage("What does a red LOS light on a fibre router usually mean?"),
    ]
    reply = model.invoke(messages)

    print(reply.content)
    print(reply.usage_metadata)


if __name__ == "__main__":
    main()
