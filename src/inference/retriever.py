from src.feature.vector_db import ChunkEmbedder, QdrantRepository
import argparse


# Access the Qdrant database and retrieves the most relevant transcript chunks using a query

class MonologueRetriever:
    def __init__(self):
        self.embedder = ChunkEmbedder()
    
    def query_retriever(self, query, limit = 5):
        qdrant = QdrantRepository()
        query_vector = self.embedder.embed_query(query)
        try: 
            responses = qdrant.search(query_vector=query_vector, limit=limit)
            for response in responses:
                print(
                f"""Score: {response.score}
                    Title: {response.payload["title"]}
                    Video url: {response.payload['video_url']}&t={int(response.payload['start_time'])}s
                    Text: {response.payload["text"]}
                    """
                )
            return responses
        finally:
            qdrant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write your own query and find out!")
    parser.add_argument("--query", type=str, required=True)

    args = parser.parse_args()
    retriever = MonologueRetriever()
    retriever.query_retriever(args.query)


        
