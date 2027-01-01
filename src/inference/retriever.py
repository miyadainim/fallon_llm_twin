from src.feature.vector_db import ChunkEmbedder, QdrantRepository
import argparse
from .schemas import RetrievedChunk
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from .exceptions import RetrieverError


# Access the Qdrant database and retrieves the most relevant transcript chunks using a query

class MonologueRetriever:
    def __init__(self, embedder = None, vector_db = None):
        self.embedder = embedder or ChunkEmbedder()
        self.qdrant = vector_db or QdrantRepository()
    
    def query_retriever(self, query, limit = 5):
        query_vector = self.embedder.embed_query(query)
        try: 
            responses = self.qdrant.search(query_vector=query_vector, limit=limit)

        except (UnexpectedResponse, ResponseHandlingException, OSError, TimeoutError) as exc:
            raise RetrieverError("Vector store search failed") from exc
        try:
            output = []
            for response in responses:
                print(
                f"""Score: {response.score}
                    Title: {response.payload["title"]}
                    Video url: {response.payload['video_url']}&t={int(response.payload['start_time'])}s
                    Text: {response.payload["text"]}
                    """
                )
                output.append(RetrievedChunk(
                    text = response.payload['text'],
                    title = response.payload['title'],
                    video_url = response.payload['video_url'],
                    start_time= response.payload['start_time'],
                    score = response.score
                ))
            return output
        except (KeyError, TypeError, ValueError) as exc:
            raise RetrieverError("Retrieved chunk payload is malformed") from exc
    def close(self):
        self.qdrant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write your own query and find out!")
    parser.add_argument("--query", type=str, required=True)

    args = parser.parse_args()
    retriever = MonologueRetriever()
    retriever.query_retriever(args.query)


        
