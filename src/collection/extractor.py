from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
)
from .db import TranscriptRepository
from .schemas import RawTranscriptDocument, TranscriptSnippet
import time, random

ytt_api = YouTubeTranscriptApi()


def extract_pending_transcripts(batch_size: int = 10, cooldown = 1200, max_consecutive_blocks = 3):
    repo = TranscriptRepository()
    failed_counts = 0
    extracted_counts = 0
    consecutive_blocks = 0
    try:
        while True:
            pending_videos = repo.get_pending_videos(limit = batch_size)
            if not pending_videos:
                print("All videos are successfully extracted")
                break
            rate_limited = False
            for video in pending_videos:
                try:
                    fetched = ytt_api.fetch(video.youtube_video_id, languages=["en-US", "en", "en-GB"])
                except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as e:
                    repo.mark_extraction_failed(video.youtube_video_id, str(e))
                    failed_counts += 1
                    continue
                except (IpBlocked, RequestBlocked) as e:
                    print(str(e))
                    rate_limited = True
                    break
                
                snippets = [
                TranscriptSnippet(
                    text=s.text,
                    start=s.start,
                    duration=s.duration,
                )
                for s in fetched]
                repo.save_extracted_transcript(video.youtube_video_id, snippets, fetched.is_generated)
                extracted_counts += 1
                consecutive_blocks = 0
                rate_limited = False
                time.sleep(random.uniform(5.0, 10.0))
            print(f"Number of successful transcript extractions: {extracted_counts}\nNumber of failed extractions: {failed_counts}")
            if rate_limited:
                consecutive_blocks += 1
                if consecutive_blocks >= max_consecutive_blocks:
                    print("Hit max consecutive IP blocks. Stopping worker.")
                    break
                print(f"Rate-limited. Cooling down for {cooldown // 60} mins...")
                time.sleep(cooldown)
            else:
                time.sleep(random.uniform(20.0, 40.0))

    finally:
        repo.close()


if __name__ == "__main__":
    extract_pending_transcripts()