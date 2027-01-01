class InferenceError(Exception):
    """Base error for the inference service."""

class RetrieverError(InferenceError):
    """Failed to embed or retrieve context from the vector store."""

class LLMTimeoutError(InferenceError):
    """The model server took longer than your configured timeout to respond."""

class LLMServiceError(InferenceError):
    """The model server couldn't be reached or rejected/failed the request."""

class LLMResponseError(InferenceError):
    """The model server returned 200 OK, but the output is unusable/malformed."""