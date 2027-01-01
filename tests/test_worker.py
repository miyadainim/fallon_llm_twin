import json
import uuid

import pytest
from qdrant_client.http.exceptions import ResponseHandlingException

from src.collection.schemas import RawTranscriptDocument, TranscriptSnippet
from src.feature.worker import process_message


class FakeRepo:
    def __init__(self, doc=None, error=None):
        self.doc = doc
        self.error = error

    def get_video_by_id(self, video_id: str):
        if self.error:
            raise self.error
        return self.doc


class FakeEmbedder:
    model_name = "fake-minilm"

    def embed_chunks(self, chunks):
        return [[0.1, 0.2, 0.3] for _ in chunks]


class FakeQdrant:
    def __init__(self, error=None):
        self.error = error
        self.points: dict[str, dict] = {}
        self.last_chunks = []

    def upsert_chunks(self, chunks, vectors):
        if self.error:
            raise self.error
        self.last_chunks = list(chunks)
        for chunk, vector in zip(chunks, vectors):
            point_id = str(
                uuid.uuid5(uuid.NAMESPACE_DNS, f"{chunk.youtube_video_id}_{chunk.chunk_index}")
            )
            self.points[point_id] = {"vector": vector, "payload": chunk.model_dump()}


def _make_doc() -> RawTranscriptDocument:
    return RawTranscriptDocument(
        youtube_video_id="vid123",
        title="Test Show",
        playlist_id="pl1",
        video_url="https://youtube.com/watch?v=vid123",
        status="extracted",
        raw_snippets=[TranscriptSnippet(text="-Welcome! -Ooh. Great joke.", start=0.0, duration=3.0)],
    )


def test_process_message_happy_path_acks_and_stamps_lineage():
    qdrant = FakeQdrant()
    body = json.dumps({"youtube_video_id": "vid123"}).encode("utf-8")

    outcome = process_message(body, FakeRepo(doc=_make_doc()), FakeEmbedder(), qdrant)

    assert outcome == "ack"
    assert len(qdrant.last_chunks) == 1
    chunk = qdrant.last_chunks[0]
    assert chunk.cleaning_version == "v2"
    assert chunk.embedding_model == "fake-minilm"
    assert chunk.indexed_at is not None
    assert chunk.text == "Welcome! Great joke."


@pytest.mark.parametrize(
    "bad_body",
    [
        b"not json",
        json.dumps({}).encode("utf-8"),
        json.dumps({"youtube_video_id": "   "}).encode("utf-8"),
    ],
)
def test_process_message_dead_letters_invalid_payload(bad_body):
    qdrant = FakeQdrant()
    outcome = process_message(bad_body, FakeRepo(doc=_make_doc()), FakeEmbedder(), qdrant)

    assert outcome == "dead_letter"
    assert len(qdrant.points) == 0


def test_process_message_dead_letters_missing_video():
    qdrant = FakeQdrant()
    body = json.dumps({"youtube_video_id": "missing"}).encode("utf-8")

    outcome = process_message(body, FakeRepo(doc=None), FakeEmbedder(), qdrant)

    assert outcome == "dead_letter"
    assert len(qdrant.points) == 0


def test_process_message_retries_on_transient_qdrant_error():
    err = ResponseHandlingException(ConnectionError("qdrant down"))
    body = json.dumps({"youtube_video_id": "vid123"}).encode("utf-8")

    outcome = process_message(body, FakeRepo(doc=_make_doc()), FakeEmbedder(), FakeQdrant(error=err))

    assert outcome == "retry"


def test_process_message_reprocessing_creates_no_duplicate_points():
    qdrant = FakeQdrant()
    repo = FakeRepo(doc=_make_doc())
    embedder = FakeEmbedder()
    body = json.dumps({"youtube_video_id": "vid123"}).encode("utf-8")

    assert process_message(body, repo, embedder, qdrant) == "ack"
    first_keys = set(qdrant.points.keys())

    assert process_message(body, repo, embedder, qdrant) == "ack"
    assert set(qdrant.points.keys()) == first_keys
