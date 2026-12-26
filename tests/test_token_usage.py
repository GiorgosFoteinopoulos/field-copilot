"""The same Claude call must give the same token counts, however it was made."""

from field_copilot.token_usage import TokenUsage, read_usage, unknown_keys

# One call: 1,500 input tokens (100 fresh, 900 from the cache, 500 written to it)
# and 50 output tokens, 20 of them thinking.
NORMAL_CALL = {
    "input": 100,
    "cache_read_input_tokens": 900,
    "cache_creation_input_tokens": 500,
    "cache_creation_ephemeral_5m_input_tokens": 500,
    "cache_creation_ephemeral_1h_input_tokens": 0,
    "output": 50,
}
STREAMED_CALL = {
    "input": 100,
    "input_cache_read": 900,
    "input_cache_creation": 0,
    "input_ephemeral_5m_input_tokens": 500,
    "input_ephemeral_1h_input_tokens": 0,
    "output": 30,
    "output_reasoning": 20,
    "total": 1550,
}
EXPECTED = TokenUsage(fresh_input=100, cache_read=900, cache_write=500, output=50)


def test_a_normal_call_counts_cached_tokens_once() -> None:
    assert read_usage(NORMAL_CALL) == EXPECTED


def test_a_streamed_call_gives_the_same_counts() -> None:
    assert read_usage(STREAMED_CALL) == EXPECTED


def test_input_is_everything_claude_had_to_read() -> None:
    assert EXPECTED.input == 1500


def test_cached_share_is_the_part_read_from_the_cache() -> None:
    assert EXPECTED.cached_share == 0.6
    assert TokenUsage().cached_share == 0.0


def test_a_call_without_caching() -> None:
    assert read_usage({"input": 80, "output": 5}) == TokenUsage(80, 0, 0, 5)


def test_a_call_without_counts_is_zero() -> None:
    assert read_usage(None) == TokenUsage()


def test_usages_can_be_added() -> None:
    assert EXPECTED + EXPECTED == TokenUsage(200, 1800, 1000, 100)


def test_known_names_are_not_reported() -> None:
    assert unknown_keys(NORMAL_CALL) == set()
    assert unknown_keys(STREAMED_CALL) == set()
    assert unknown_keys(None) == set()


def test_a_new_name_with_tokens_in_it_is_reported() -> None:
    assert unknown_keys({"input": 10, "input_audio": 7, "input_video": 0}) == {
        "input_audio"
    }
