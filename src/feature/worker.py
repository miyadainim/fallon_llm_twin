from src.collection.cdc import RabbitSettings
from src.collection.db import TranscriptRepository
from .chunking import chunk_transcript
import json, pika
from .vector_db import ChunkEmbedder, QdrantClient,QdrantRepository
from datetime import datetime, timezone
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from pymongo.errors import PyMongoError


def process_message(body: bytes, repo, embedder, qdrant) -> str:
    # 1. Parse JSON + check youtube_video_id
    #    If bad JSON / missing key / doc is None -> return "dead_letter"
    # 2. Chunk, stamp lineage, embed, upsert into qdrant
    # 3. Return "ack"
    # (If Qdrant/Mongo raises a transient error, let it propagate or return "retry")

    try:
        payload = json.loads(body)
        video_id = payload["youtube_video_id"]
        if not isinstance(video_id, str) or not video_id.strip():
            return "dead_letter"
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError, KeyError):
        return "dead_letter"
    try:
        doc = repo.get_video_by_id(video_id)
        if doc is None:
            return "dead_letter"
        chunks = chunk_transcript(doc)
        now = datetime.now(timezone.utc).isoformat()
        for chunk in chunks:
            chunk.embedding_model = embedder.model_name
            chunk.indexed_at = now
        if chunks:
            vectors = embedder.embed_chunks(chunks)
            qdrant.upsert_chunks(chunks, vectors)
            print(f"Successful chunking for video {video_id}\nTotal chunks for the video is {len(chunks)}")
    except (ResponseHandlingException, UnexpectedResponse, PyMongoError, OSError, TimeoutError):
        return "retry"
    return "ack"



def run_workers():
    
    #Establishing MongoDB connection
    repo = TranscriptRepository()

    # Creating embedder instance
    embedder = ChunkEmbedder()

    #Establishing qdrant connection
    qdrant = QdrantRepository()

    #Estabishing RabbitMQ connection
    settings = RabbitSettings()
    credentials = pika.PlainCredentials(
    settings.RABBITMQ_DEFAULT_USER,
    settings.RABBITMQ_DEFAULT_PASS,
    )
    parameters = pika.ConnectionParameters(
        host=settings.rabbitmq_host,
        port=settings.rabbitmq_port,
        credentials=credentials,
    )
    connection = pika.BlockingConnection(parameters)
    channel = connection.channel()
    channel.queue_declare(queue=settings.rabbitmq_queue, durable=True)
    channel.basic_qos(prefetch_count= 1)



    def on_message(ch, method, properties, body):
        outcome = process_message(body, repo, embedder, qdrant)
        if outcome == "ack":
            ch.basic_ack(delivery_tag=method.delivery_tag)
        elif outcome == "retry":
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)
        else:
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)


    channel.basic_consume(queue= settings.rabbitmq_queue, on_message_callback= on_message, auto_ack= False)
    try:
        channel.start_consuming()
    except KeyboardInterrupt:
        print("You interrupted the listening process")
        channel.stop_consuming()

    finally:
        repo.close()
        if not connection.is_closed:
            connection.close()
        qdrant.close()


if __name__ == "__main__":
    run_workers()

    
