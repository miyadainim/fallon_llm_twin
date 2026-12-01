from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class TranscriptSnippet(BaseModel):
    text: str
    start: float
    duration: float


class RawTranscriptDocument(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    youtube_video_id: str = Field(alias="_id")
    title: str
    playlist_id: str
    video_url: str
    uploader_id: str | None = None
    status: Literal["pending", "extracted", "failed"] = "pending"
    is_generated: bool | None = None
    raw_snippets: list[TranscriptSnippet] | None = None
    error_reason: str | None = None
    discovered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))