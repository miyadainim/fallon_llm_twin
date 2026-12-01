import yt_dlp
from .db import TranscriptRepository
from .schemas import RawTranscriptDocument


ydl_opts = {
    "extract_flat": True,      # Metadata only—DO NOT download video/audio files!
    "playlistend": 10,      # Cap how many items to scan (e.g., 20 or 50)
    "quiet": True,             # Suppress noisy progress bars in terminal
    "ignoreerrors": True,      # Skip deleted/private videos instead of crashing
}


def discovering_videos(url = "https://www.youtube.com/playlist?list=PLykzf464sU99E4jowuolAKXdUckhfo5DU"):
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if not info:
            print("Failed to get playlist metadata")
            return
    repo = TranscriptRepository()
    try:
        list_of_entries = info.get("entries", [])
        no_of_successful_scans = 0 
        playlist_id = info.get("id", "unknown_playlist")
        uploader_id = info.get("uploader_id")

        for i in list_of_entries:
            if i is None:
                continue
            doc = RawTranscriptDocument(
                        youtube_video_id=i["id"],
                        title=i.get("title") or "Untitled Video",
                        playlist_id=playlist_id,
                        video_url=i.get("url") or f"https://www.youtube.com/watch?v={i['id']}",
                        uploader_id=i.get("uploader_id") or uploader_id,
                        status="pending",
                    )
            repo.upsert_discovered_video(doc)
            no_of_successful_scans += 1
        print(f"Successful Discovered Videos: {no_of_successful_scans}, Missing Videos:{len(list_of_entries)- no_of_successful_scans}")
    finally:
        repo.close()

    
if __name__ == "__main__":
    discovering_videos()