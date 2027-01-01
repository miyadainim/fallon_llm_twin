from src.collection.schemas import RawTranscriptDocument, TranscriptSnippet
from src.feature.chunking import chunk_transcript


def _make_doc(snippets: list[TranscriptSnippet] | None) -> RawTranscriptDocument:
    return RawTranscriptDocument(
        youtube_video_id="abc123",
        title="Test Monologue",
        playlist_id="pl1",
        video_url="https://youtube.com/watch?v=abc123",
        status="extracted",
        raw_snippets=snippets,
    )


def test_chunk_transcript_empty_or_noise_only_returns_empty_list():
    assert chunk_transcript(_make_doc(None)) == []
    assert chunk_transcript(_make_doc([])) == []
    noise_only = [TranscriptSnippet(text="[Applause] -Ooh.", start=0.0, duration=2.0)]
    assert chunk_transcript(_make_doc(noise_only)) == []


def test_chunk_transcript_does_not_mutate_input_doc():
    original_text = "[Laughter] -Welcome everyone!"
    doc = _make_doc([TranscriptSnippet(text=original_text, start=0.0, duration=3.0)])

    chunks = chunk_transcript(doc)

    assert len(chunks) == 1
    assert chunks[0].text == "Welcome everyone!"
    assert doc.raw_snippets[0].text == original_text


def test_chunk_transcript_respects_max_chars_overlap_timestamps_and_version():
    snippets = [
        TranscriptSnippet(text="First line here.", start=0.0, duration=2.0),   # 16 chars
        TranscriptSnippet(text="Second line here.", start=2.0, duration=2.0),  # 17 chars
        TranscriptSnippet(text="Third line here.", start=4.0, duration=3.0),   # 16 chars
    ]
    doc = _make_doc(snippets)

    chunks = chunk_transcript(doc, max_chars=35, overlap_snippets=1)

    assert len(chunks) == 2
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "First line here. Second line here."
    assert chunks[0].start_time == 0.0
    assert chunks[0].end_time == 4.0
    assert chunks[0].cleaning_version == "v2"

    assert chunks[1].chunk_index == 1
    assert chunks[1].text == "Second line here. Third line here."
    assert chunks[1].start_time == 2.0
    assert chunks[1].end_time == 7.0
    assert chunks[1].cleaning_version == "v2"
