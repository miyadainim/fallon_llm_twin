from pydantic_settings import BaseSettings
from sentence_transformers import SentenceTransformer
from .schemas import TranscriptChunk
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid


class QdrantSettings(BaseSettings):
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "fallon_monologues"
    qdrant_timeout_seconds: float = 5

class ChunkEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
    def embed_chunks(self, chunks: list[TranscriptChunk]):
        encoded = self.model.encode([c.text for c in chunks])
        return encoded.tolist()
    def embed_query(self, query: str) -> list[float]:
        query_vector = self.model.encode(query)
        return query_vector.tolist()
    
class QdrantRepository:
    def __init__(self, settings: QdrantSettings| None = None):
        self.settings = settings or QdrantSettings()
        self.client = QdrantClient(
            host= self.settings.qdrant_host,
            port= self.settings.qdrant_port,
            timeout= self.settings.qdrant_timeout_seconds
                    
        )
        if not self.client.collection_exists(self.settings.qdrant_collection):
            self.client.create_collection(
                collection_name = self.settings.qdrant_collection, 
                vectors_config = VectorParams(size = 384, distance = Distance.COSINE))
    def upsert_chunks(self, chunks: list[TranscriptChunk] , vectors):
        if not chunks:
            return
        points =[]
        list_of_id = set()
        for chunk, vector in zip(chunks, vectors):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{chunk.youtube_video_id}_{chunk.chunk_index}"))
            points.append(
                PointStruct(
                    id = point_id,
                    vector = vector,
                    payload= chunk.model_dump()
                ))
            list_of_id.add(chunk.youtube_video_id)
        self.client.upsert(collection_name= self.settings.qdrant_collection, points = points)
        print(f"Successfully inserted the following videos:{list_of_id}")

    def search(self, query_vector: list[float], limit: int = 5):
        response = self.client.query_points(
            collection_name= self.settings.qdrant_collection,
            query= query_vector,
            limit = limit
        )
        # Returns a list of ScoredPoint with point.score = similarity score and point.payload = the chunk.model_dump() contents
        return response.points

    def close(self):
        self.client.close()

    




