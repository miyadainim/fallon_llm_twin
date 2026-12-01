from pydantic_settings import BaseSettings, SettingsConfigDict
import pika,json
from .db import TranscriptRepository
import argparse

class RabbitSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    RABBITMQ_DEFAULT_USER: str
    RABBITMQ_DEFAULT_PASS: str
    rabbitmq_host: str = "localhost"
    rabbitmq_port: int = 5672
    rabbitmq_queue: str = "transcript_extracted"

class RabbitMQPublisher:
    def __init__(self, settings: RabbitSettings | None = None):
        self.settings = settings or RabbitSettings()
        credentials = pika.PlainCredentials(self.settings.RABBITMQ_DEFAULT_USER, self.settings.RABBITMQ_DEFAULT_PASS)
        parameters = pika.ConnectionParameters(
            host= self.settings.rabbitmq_host, 
            port = self.settings.rabbitmq_port,
            credentials= credentials,
            heartbeat= 0)
        
        self.connection = pika.BlockingConnection(parameters)
        self.channel = self.connection.channel()

        self.channel.queue_declare(queue=self.settings.rabbitmq_queue, durable=True)

    def publish_video_id(self, video_id):
        json_dump = json.dumps({"youtube_video_id": video_id})
        publish = self.channel.basic_publish(
            exchange="",
            routing_key= self.settings.rabbitmq_queue,
            body = json_dump,
            properties= pika.BasicProperties(
                delivery_mode= pika.DeliveryMode.Persistent,
                content_type= "application/json"
            )
        )
        return publish
    

    
    # Clean up
    def close(self):
        if self.connection and not self.connection.is_closed:
            self.connection.close()

def backfill_extracted_videos(repo, publisher):
    video_id = repo.get_extracted_video_ids()
    count = 0
    for i in video_id:
        publisher.publish_video_id(i)
        count += 1
    return count 

pipeline = [
    {
        "$match":{
            "operationType": {"$in": ["insert","update","replace"]},
            "fullDocument.status":"extracted"
        }
    }
]

def watch_extracted_videos(repo, publisher):
    with repo.collection.watch(pipeline, full_document="updateLookup") as stream:
        for change in stream:
            video_id = change["fullDocument"]["_id"]
            publisher.publish_video_id(video_id)
            print(f"Published CDC event for {video_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MongoDB DCD watcher for extracted transcripts")
    parser.add_argument(
        "--backfill",
        action = "store_true",
        help = "Publish all already extracted video IDs before watching live changes"
    )
    args = parser.parse_args()

    repo = TranscriptRepository()
    publisher = RabbitMQPublisher()
    

    try:
        if args.backfill:
            x = backfill_extracted_videos(repo, publisher)
            print(f"Backfilled {x} number of videos")
        watch_extracted_videos(repo, publisher)

    except KeyboardInterrupt:
        print("You interrupted the process")
    finally:
        repo.close()
        publisher.close()