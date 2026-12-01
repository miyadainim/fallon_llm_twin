from pydantic_settings import BaseSettings, SettingsConfigDict
from .schemas import RawTranscriptDocument, TranscriptSnippet
from pymongo import MongoClient
from datetime import datetime, timezone

class MongoSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mongo_uri: str = "mongodb://localhost:27017/?replicaSet=rs0"
    mongo_db_name: str = "fallon_twin"




class TranscriptRepository:
    def __init__(self, settings: MongoSettings | None = None) -> None:
        self.settings = settings or MongoSettings()
        self.client = MongoClient(self.settings.mongo_uri)
        self.collection = self.client[self.settings.mongo_db_name]["raw_transcripts"]

    def close(self) -> None:
        self.client.close()
        
    #Stage 1: Discovery
    def upsert_discovered_video(self, doc: RawTranscriptDocument):
        item = self.collection.update_one(
        {"_id": doc.youtube_video_id},  # 1. Filter: match by primary key
        {
            "$set": {                   # 2. Always update fresh metadata
                "title": doc.title,
                "playlist_id": doc.playlist_id,
                "video_url": doc.video_url,
                "uploader_id": doc.uploader_id,
                "updated_at": datetime.now(timezone.utc),
            },
            "$setOnInsert": {           # 3. ONLY run if this video is brand-new!
                "status": "pending",
                "discovered_at": doc.discovered_at,
            },
        },
        upsert=True,    
        )
        return item
    #Stage 2: Extraction
    def get_pending_videos(self, limit: int = 50) -> list[RawTranscriptDocument]:
        cursor = self.collection.find({"status": "pending"}).limit(limit)
        return [RawTranscriptDocument.model_validate(item) for item in cursor]
    
    #Stage 2: Extraction
    def save_extracted_transcript(
        self,
        video_id: str,
        snippets: list[TranscriptSnippet],
        is_generated: bool,
    ) -> None:
        self.collection.update_one(
            {"_id": video_id},
            {
                "$set": {
                    "status": "extracted",
                    "is_generated": is_generated,
                    "raw_snippets": [s.model_dump() for s in snippets],
                    "error_reason": None,
                    "updated_at": datetime.now(timezone.utc),
                }
            },
        )

    #Stage 2: Extraction
    def mark_extraction_failed(self, video_id: str, error_reason: str) -> None:
        self.collection.update_one(
            {"_id": video_id},
            {
                "$set": {
                    "status": "failed",
                    "error_reason": error_reason,
                    "updated_at": datetime.now(timezone.utc),
                }
            },
        )
    def get_extracted_video_ids(self) -> list[str]:
        cursor = self.collection.find(
            {"status":"extracted"},
            {"_id":1})
        return [doc["_id"] for doc in cursor]
    
    def get_video_by_id(self, video_id:str) -> RawTranscriptDocument | None:
        doc = self.collection.find_one({"_id":video_id})
        if doc is None:
            return None
        else: 
            return RawTranscriptDocument.model_validate(doc)