"""Creating the chat models the agent talks to, each with its own name in traces."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from field_copilot.config import Settings

ANALYSIS_CALL = "analyse-question"
"""The name in Langfuse of the call that works out what the user wants."""

ANSWER_CALL = "answer-question"
"""The name in Langfuse of the calls that choose tools and write the answer."""


def create_chat_model(settings: Settings, name: str | None = None) -> BaseChatModel:
    """The configured Claude model. Its calls appear in Langfuse under this name.

    Without a name, LangChain uses the class name, ChatAnthropic, for every call.
    """
    return init_chat_model(
        settings.model_name,
        model_provider="anthropic",
        api_key=settings.anthropic_api_key,
        max_tokens=settings.max_tokens,
        name=name,
    )


def create_analysis_model(settings: Settings) -> BaseChatModel:
    """The model for the understand step."""
    return create_chat_model(settings, name=ANALYSIS_CALL)


def create_answer_model(settings: Settings) -> BaseChatModel:
    """The model for the model step."""
    return create_chat_model(settings, name=ANSWER_CALL)
