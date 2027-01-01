from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError

from src.inference.exceptions import (
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
)
from src.inference.rag import FallonTwinRAG, LLMSettings
from src.inference.schemas import RetrievedChunk

"""This test aims to tests the following:
1. Gluing data together correctly (Happy Path)

- Did it take the retrieved chunks and actually put their text into the system prompt sent to the LLM?
- Did it turn each chunk into a SourceClip with the right timestamped URL (&t=12s)?
- Did it return a valid GenerateResponse with the LLM's answer and configured model name?

2. Translating LLM failures into your domain errors

- When the LLM times out (APITimeoutError), does it become LLMTimeoutError (and not get swallowed as LLMServiceError)?
- When the LLM is unreachable (APIConnectionError), does it become LLMServiceError?

3. Rejecting garbage 200 OK responses from the LLM

- When the model returns no choices ([]), or returns empty / whitespace / None content, does it raise LLMResponseError instead of crashing with IndexError or silently returning a blank monologue?"""


class FakeRetriever:
    def __init__(self, chunks=None, error=None):
        self.chunks = chunks or []
        self.error = error

    def query_retriever(self, query: str, limit: int):
        if self.error:
            raise self.error
        return self.chunks


class FakeClient:
    def __init__(self, response=None, error=None):
        self.last_kwargs = None

        def create(**kwargs):
            self.last_kwargs = kwargs
            if error:
                raise error
            return response

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def _make_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        text="Everyone loves iced coffee in winter.",
        title="Monologue 1",
        video_url="https://youtube.com/watch?v=abc",
        start_time=12.7,
        score=0.91,
    )


def _make_llm_response(content: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_rag(retriever, client) -> FallonTwinRAG:
    return FallonTwinRAG(
        settings=LLMSettings(llm_model="fake-model"),
        retriever=retriever,
        client=client,
    )


def test_generate_returns_response_with_timestamped_source_and_context():
    chunk = _make_chunk()
    client = FakeClient(response=_make_llm_response("Here is my coffee monologue."))
    rag = _make_rag(retriever=FakeRetriever(chunks=[chunk]), client=client)

    result = rag.generate("coffee", limit=1)

    assert result.answer == "Here is my coffee monologue."
    assert result.model == "fake-model"
    assert result.retrieval_ms >= 0.0
    assert result.generation_ms >= 0.0
    assert len(result.sources) == 1
    assert result.sources[0].timestamped_youtube_url == "https://youtube.com/watch?v=abc&t=12s"
    assert chunk.text in client.last_kwargs["messages"][0]["content"]


def test_generate_wraps_timeout_error():
    req = httpx.Request("POST", "http://test/v1/chat/completions")
    rag = _make_rag(
        retriever=FakeRetriever(chunks=[_make_chunk()]),
        client=FakeClient(error=APITimeoutError(request=req)),
    )

    with pytest.raises(LLMTimeoutError):
        rag.generate("coffee")


def test_generate_wraps_connection_error():
    req = httpx.Request("POST", "http://test/v1/chat/completions")
    rag = _make_rag(
        retriever=FakeRetriever(chunks=[_make_chunk()]),
        client=FakeClient(error=APIConnectionError(request=req)),
    )

    with pytest.raises(LLMServiceError):
        rag.generate("coffee")


def test_generate_raises_on_empty_choices():
    rag = _make_rag(
        retriever=FakeRetriever(chunks=[_make_chunk()]),
        client=FakeClient(response=SimpleNamespace(choices=[])),
    )

    with pytest.raises(LLMResponseError):
        rag.generate("coffee")


@pytest.mark.parametrize("bad_content", ["", "   ", None])
def test_generate_raises_on_empty_or_invalid_content(bad_content):
    rag = _make_rag(
        retriever=FakeRetriever(chunks=[_make_chunk()]),
        client=FakeClient(response=_make_llm_response(bad_content)),
    )

    with pytest.raises(LLMResponseError):
        rag.generate("coffee")
