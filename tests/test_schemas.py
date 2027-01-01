import pytest
from pydantic import ValidationError
from src.inference.schemas import GenerateRequest


def test_generate_request_strips_whitespace():
    # Arrange & Act
    req = GenerateRequest(query="  coffee  ")

    # Assert
    assert req.query == "coffee"
    assert req.limit == 3


def test_generate_request_rejects_blank_query():
    with pytest.raises(ValidationError):
        GenerateRequest(query="   ")

@pytest.mark.parametrize("bad_limit", [0, 21])
def test_generate_request_rejects_invalid_limits(bad_limit):
    with pytest.raises(ValidationError):
        GenerateRequest(query="coffee", limit=bad_limit)