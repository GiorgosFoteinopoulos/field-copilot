"""Creating the chat model the agent talks to."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from field_copilot.config import Settings


def create_chat_model(settings: Settings) -> BaseChatModel:
    return init_chat_model(
        settings.model_name,
        model_provider="anthropic",
        api_key=settings.anthropic_api_key,
        max_tokens=settings.max_tokens,
    )
