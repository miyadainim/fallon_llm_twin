from pydantic import BaseModel, Field, StringConstraints
from typing import Annotated, Literal


class SourceClip(BaseModel):
    title : str
    timestamped_youtube_url : str
    similarity_score: float


class GenerateRequest(BaseModel):
    query: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length= 1, max_length=500)
    ]
    limit: int = Field(default=3, ge=1, le=20)


class GenerateResponse(BaseModel):
    answer : str
    sources : list[SourceClip]
    model : str
    latency_ms : float
    retrieval_ms : float = 0.0
    generation_ms : float = 0.0


class FeedbackRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    answer: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    rating: Literal["up", "down"]
    latency_ms: float = 0.0

class RetrievedChunk(BaseModel):
    text: str
    title: str
    video_url: str 
    start_time: float
    score: float