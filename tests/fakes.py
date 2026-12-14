"""Fake models shared by the tests."""

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from pydantic import Field

from field_copilot.embeddings import EMBEDDING_DIMENSIONS
from field_copilot.knowledge import SearchHit
from field_copilot.models import Role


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


class KeywordEmbeddings(Embeddings):
    """A fake embedding model: one dimension per keyword, counting how often it appears.

    Texts that share keywords get similar vectors. That is enough to test the search
    without downloading a real model.
    """

    def __init__(self, keywords: list[str]) -> None:
        self.keywords = keywords

    def _vector(self, text: str) -> list[float]:
        words = re.findall(r"\w+", text.lower())
        counts = [float(words.count(keyword)) for keyword in self.keywords]
        return counts + [0.0] * (EMBEDDING_DIMENSIONS - len(counts))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeKnowledgeBase:
    """A fake knowledge base: returns prepared hits and records every search."""

    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.searches: list[tuple[str, Role]] = []

    def search(self, question: str, role: Role) -> list[SearchHit]:
        self.searches.append((question, role))
        return self.hits
