from fastapi.testclient import TestClient
from src.inference.api import app, get_rag
from src.inference.exceptions import RetrieverError, LLMResponseError, LLMTimeoutError, LLMServiceError
from src.inference.schemas import GenerateResponse

"""This test aims to test 
1. """


class FakeRAG:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.settings = type("S", (), {"llm_model": "fake-model"})()

    def generate(self, query: str, limit: int = 3):
        if self.error:
            raise self.error
        return self.response


def test_generate_returns_503_on_retriever_error():
    # Arrange: override get_rag BEFORE making the request
    app.dependency_overrides[get_rag] = lambda: FakeRAG(error=RetrieverError("down"))
    client = TestClient(app)

    try:
        # Act
        resp = client.post("/generate", json={"query": "coffee"})

        # Assert
        assert resp.status_code == 503
        assert "unavailable" in resp.json()["detail"].lower()
    finally:
        # Always clean up so this override doesn't leak into other tests!
        app.dependency_overrides.clear()


def test_generate_returns_healthy_200():
    app.dependency_overrides[get_rag] = lambda: FakeRAG()
    client = TestClient(app)
    try:
        resp = client.get("/health")

        assert resp.status_code == 200
        data = resp.json()
        assert data["model"] == "fake-model"
    finally:
        app.dependency_overrides.clear()

def test_generate_valid_body():
    response = GenerateResponse(
        answer="This is Coffee",
        sources = [],
        model = "fake-model",
        latency_ms= 0.5
    )
    app.dependency_overrides[get_rag] = lambda: FakeRAG(response=response)
    client = TestClient(app)
    try:
        resp = client.post("/generate", json={"query": "coffee"})

        assert resp.status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_generate_bad_query():
    app.dependency_overrides[get_rag] = lambda: FakeRAG()
    client = TestClient(app)

    try:
        # Act
        resp = client.post("/generate", json={"query": "    "})

        # Assert
        assert resp.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_generate_timeout():
    app.dependency_overrides[get_rag] = lambda: FakeRAG(error = LLMTimeoutError("timeout"))
    client = TestClient(app)

    try:
        # Act
        resp = client.post("/generate", json={"query": "coffee"})

        # Assert
        assert resp.status_code == 504
    finally:
        app.dependency_overrides.clear()

def test_generate_service_error():
    app.dependency_overrides[get_rag] = lambda: FakeRAG(error = LLMServiceError("down"))
    client = TestClient(app)

    try:
        # Act
        resp = client.post("/generate", json={"query": "coffee"})

        # Assert
        assert resp.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_generate_response_error():
    app.dependency_overrides[get_rag] = lambda: FakeRAG(error = LLMResponseError("empty"))
    client = TestClient(app)

    try:
        # Act
        resp = client.post("/generate", json={"query": "coffee"})

        # Assert
        assert resp.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_serve_ui_returns_html():
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Jimmy Fallon LLM Twin" in resp.text


def test_submit_feedback_records_valid_rating():
    client = TestClient(app)
    resp = client.post(
        "/feedback",
        json={
            "query": "coffee",
            "answer": "Here is a joke.",
            "model": "fake-model",
            "rating": "up",
            "latency_ms": 120.5,
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "recorded"}


def test_submit_feedback_rejects_invalid_rating():
    client = TestClient(app)
    resp = client.post(
        "/feedback",
        json={
            "query": "coffee",
            "answer": "Here is a joke.",
            "model": "fake-model",
            "rating": "meh",
        },
    )
    assert resp.status_code == 422