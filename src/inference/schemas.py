from pydantic import BaseModel, Field


class SourceClip(BaseModel):
    
    title : str
    timestamped_youtube_url : str
    similarity_score: float


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    limit: int = Field(default=3, ge=1, le=20)


class GenerateResponse(BaseModel):
    
    answer : str
    sources : list[SourceClip]
    model : str
    latency_ms : float