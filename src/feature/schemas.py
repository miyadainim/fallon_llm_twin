from pydantic import BaseModel, ConfigDict


class TranscriptChunk(BaseModel):

    model_config = ConfigDict(populate_by_name=True)
    youtube_video_id: str
    title: str
    video_url: str
    chunk_index: int
    text: str 
    start_time: float
    end_time: float
    cleaning_version: str = "v2"
    embedding_model: str | None = None
    indexed_at: str | None = None

