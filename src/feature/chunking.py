from src.collection.schemas import RawTranscriptDocument
from .cleaning import clean_snippets, CLEANING_VERSION
from .schemas import TranscriptChunk

def chunk_transcript(doc:RawTranscriptDocument, max_chars: int = 800, overlap_snippets: int = 2):
    if not doc.raw_snippets:
        return []
    cleaned = clean_snippets(doc.raw_snippets)
    
    if not cleaned:
        return []
    
    
    queue = []
    total_char=0
    chunk_index = 0
    final_chunks = []
    for text in cleaned:
        if queue and (total_char + len(text.text) > max_chars):

            chunk = TranscriptChunk(
                youtube_video_id= doc.youtube_video_id,
                title= doc.title,
                video_url = doc.video_url,
                chunk_index = chunk_index,
                text = " ".join([i.text for i in queue]),
                start_time = queue[0].start,
                end_time = queue[-1].start + queue[-1].duration,
                cleaning_version = CLEANING_VERSION
            )
            queue = queue[-overlap_snippets:] if overlap_snippets > 0 else []
            chunk_index += 1
            total_char = sum(len(i.text) for i in queue)
            final_chunks.append(chunk)
        
        queue.append(text)
        total_char += len(text.text)

    if queue:
        final_chunks.append(
            TranscriptChunk(
            youtube_video_id= doc.youtube_video_id,
            title= doc.title,
            video_url = doc.video_url,
            chunk_index = chunk_index,
            text = " ".join([i.text for i in queue]),
            start_time = queue[0].start,
            end_time = queue[-1].start + queue[-1].duration)

        )

    # Returns List of TranscriptChunks
    return final_chunks

        
