"""Fake chat models shared by the tests."""

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from pydantic import Field


class FakeToolModel(GenericFakeChatModel):
    """A fake chat model that replays prepared replies and accepts tools."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "FakeToolModel":
        return self


class CountingFakeModel(FakeToolModel):
    """A fake model that also records how many messages each call received."""

    message_counts: list[int] = Field(default_factory=list)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.message_counts.append(len(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)
