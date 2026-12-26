"""Application settings, read from environment variables and the .env file."""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: SecretStr
    model_name: str = "claude-haiku-5-5"
    max_tokens: int = 1024
    database_url: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "http://localhost:3000"
    environment: str = Field(
        default="development", max_length=40, pattern=r"^[a-z0-9_-]+$"
    )
    release: str | None = None
    git_commit: str | None = None
    """The commit a Docker image was built from. The Dockerfile sets it."""

    @field_validator("environment")
    @classmethod
    def not_reserved(cls, value: str) -> str:
        """Langfuse keeps environment names starting with 'langfuse' for itself."""
        if value.startswith("langfuse"):
            raise ValueError("must not start with 'langfuse'")
        return value


@lru_cache
def get_settings() -> Settings:
    """Create the settings once, then return the same object on every call."""
    return Settings()  # pyright: ignore[reportCallIssue]
