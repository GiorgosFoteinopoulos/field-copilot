"""Embeddings: turning text into vectors of numbers that capture its meaning."""

from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384
MODEL_CACHE_DIR = Path.home() / ".cache" / "fastembed"


class LocalEmbeddings(Embeddings):
    """An embedding model that runs on this computer, through fastembed."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self._model = TextEmbedding(model_name, cache_dir=str(MODEL_CACHE_DIR))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """One vector per document, in the same order as the texts."""
        return [vector.tolist() for vector in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """The vector of a question, to compare with the documents' vectors."""
        [vector] = self._model.query_embed(text)
        return vector.tolist()


@lru_cache
def create_embeddings() -> Embeddings:
    """One shared model: loading it takes a moment, so we do it once."""
    return LocalEmbeddings()
