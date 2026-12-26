"""Reading the token counts that Langfuse stores for one model call.

Langfuse keeps the counts in a dictionary, and the names in it depend on how Claude
was called. A normal call and a streamed call name the same tokens differently.
"""

from collections.abc import Mapping
from dataclasses import dataclass

CACHE_READ_KEYS = ("cache_read_input_tokens", "input_cache_read")
"""Tokens read from the cache: after a normal call, after a streamed call."""

CACHE_WRITE_TOTAL_KEYS = ("cache_creation_input_tokens", "input_cache_creation")
"""All tokens written to the cache: after a normal call, after a streamed call."""

CACHE_WRITE_PART_KEYS = (
    "cache_creation_ephemeral_5m_input_tokens",
    "cache_creation_ephemeral_1h_input_tokens",
    "input_ephemeral_5m_input_tokens",
    "input_ephemeral_1h_input_tokens",
)
"""The same written tokens again, split by how long the cache keeps them."""

OUTPUT_KEYS = ("output", "output_reasoning")
"""The answer. A streamed call lists the model's thinking separately."""

KNOWN_KEYS = {
    "input",
    "total",
    *CACHE_READ_KEYS,
    *CACHE_WRITE_TOTAL_KEYS,
    *CACHE_WRITE_PART_KEYS,
    *OUTPUT_KEYS,
}


@dataclass(frozen=True)
class TokenUsage:
    """Token counts that never overlap, so they can be added safely."""

    fresh_input: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0

    @property
    def input(self) -> int:
        """Everything Claude had to read, whether it came from the cache or not."""
        return self.fresh_input + self.cache_read + self.cache_write

    @property
    def cached_share(self) -> float:
        """The part of the input that came from the cache, from 0.0 to 1.0."""
        return self.cache_read / self.input if self.input else 0.0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            fresh_input=self.fresh_input + other.fresh_input,
            cache_read=self.cache_read + other.cache_read,
            cache_write=self.cache_write + other.cache_write,
            output=self.output + other.output,
        )


def read_usage(details: Mapping[str, int] | None) -> TokenUsage:
    """The tokens of one model call, from Langfuse's usage_details."""
    if details is None:
        return TokenUsage()

    def add_up(keys: tuple[str, ...]) -> int:
        return sum(details.get(key, 0) for key in keys)

    return TokenUsage(
        fresh_input=details.get("input", 0),
        cache_read=add_up(CACHE_READ_KEYS),
        # A normal call gives the total and its parts: the same tokens twice. A
        # streamed call gives the parts and a total of 0. The larger one is right.
        cache_write=max(add_up(CACHE_WRITE_TOTAL_KEYS), add_up(CACHE_WRITE_PART_KEYS)),
        output=add_up(OUTPUT_KEYS),
    )


def unknown_keys(details: Mapping[str, int] | None) -> set[str]:
    """Names with tokens in them that read_usage does not count."""
    return {
        key for key, count in (details or {}).items() if count and key not in KNOWN_KEYS
    }
