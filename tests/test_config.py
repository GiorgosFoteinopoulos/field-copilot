import pytest
from langchain_anthropic import ChatAnthropic
from pydantic import SecretStr

from field_copilot.config import Settings
from field_copilot.llm import create_chat_model


@pytest.fixture
def settings() -> Settings:
    return Settings(anthropic_api_key=SecretStr("sk-ant-test-123"))


def test_defaults_are_used_when_not_set(settings: Settings) -> None:
    assert settings.model_name == "claude-haiku-5-5"


def test_api_key_is_hidden_when_printed(settings: Settings) -> None:
    assert "sk-ant-test-123" not in str(settings)
    assert settings.anthropic_api_key.get_secret_value() == "sk-ant-test-123"


def test_chat_model_uses_the_settings(settings: Settings) -> None:
    model = create_chat_model(settings)

    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-haiku-5-5"
    assert model.max_tokens == 1024
