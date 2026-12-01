from src.collection.cdc import RabbitSettings
from src.collection.db import TranscriptRepository
from .chunking import chunk_transcript
import json, pika
from .vector_db import ChunkEmbedder, QdrantClient,QdrantRepository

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
        try:
            video_id = json.loads(body)["youtube_video_id"]
            doc = repo.get_video_by_id(video_id)
            if doc is None:
                ch.basic_nack(delivery_tag = method.delivery_tag, requeue = False)
                return

            chunks = chunk_transcript(doc)
            if chunks:
                vectors = embedder.embed_chunks(chunks)
                qdrant.upsert_chunks(chunks, vectors)
            print(f"Successful chunking for video {video_id}\nTotal chunks for the video is {len(chunks)}")
            ch.basic_ack(delivery_tag = method.delivery_tag)
        
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Invalid message payload: {e}")
            ch.basic_nack(delivery_tag = method.delivery_tag, requeue = False)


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

    
