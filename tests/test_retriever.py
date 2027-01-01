from types import SimpleNamespace
import pytest

from src.inference.exceptions import RetrieverError
from src.inference.retriever import MonologueRetriever
from src.inference.schemas import RetrievedChunk


class FakeEmbedder:
    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeVectorDB:
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error

    def search(self, query_vector, limit):
        if self.error:
            raise self.error
        return self.results

    def close(self):
        pass


def test_query_retriever_returns_chunks():
    # Arrange
    fake_point = SimpleNamespace(
        score=0.9,
        payload={
            "text": "Coffee joke",
            "title": "Monologue 1",
            "video_url": "https://youtube.com/watch?v=abc",
            "start_time": 12.0,
        },
    )
    retriever = MonologueRetriever(
        embedder=FakeEmbedder(),
        vector_db=FakeVectorDB(results=[fake_point]),
    )

    # Act
    chunks = retriever.query_retriever("coffee", limit=1)

    # Assert
    assert len(chunks) == 1
    assert isinstance(chunks[0], RetrievedChunk)
    assert chunks[0].video_url == "https://youtube.com/watch?v=abc"


def test_query_retriever_wraps_timeout_as_retriever_error():
    retriever = MonologueRetriever(
        embedder=FakeEmbedder(),
        vector_db=FakeVectorDB(error=TimeoutError("qdrant down")),
    )

    with pytest.raises(RetrieverError):
        retriever.query_retriever("coffee")


def test_query_retriever_malformed_outputs():
    result = SimpleNamespace(
        score=0.9,
        payload={
            "text": "Coffee joke",
            "video_url": "https://youtube.com/watch?v=abc",
            "start_time": 12.0,
        },
    )
    retriever = MonologueRetriever(
        embedder=FakeEmbedder(),
        vector_db=FakeVectorDB(results= [result])
    )

    with pytest.raises(RetrieverError):
        retriever.query_retriever("coffee")
