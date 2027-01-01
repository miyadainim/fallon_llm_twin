from src.collection.schemas import TranscriptSnippet
from src.feature.cleaning import CLEANING_VERSION, clean_snippet_text, clean_snippets


def test_clean_snippet_text_strips_stage_cues_and_music_symbols():
    raw = "[Laughter] Welcome ♪ to the\nshow! [Applause]"
    assert clean_snippet_text(raw) == "Welcome to the show!"


def test_clean_snippet_text_strips_audience_reactions_and_speaker_dashes():
    raw = "-Welcome back! -Ooh. -Aww. That joke landed -Whoa!"
    assert clean_snippet_text(raw) == "Welcome back! That joke landed"


def test_clean_snippet_text_preserves_hyphenated_words():
    raw = "-We love two-factor auth and self-checkout machines."
    assert clean_snippet_text(raw) == "We love two-factor auth and self-checkout machines."


def test_clean_snippets_drops_empty_entries_after_cleaning():
    snippets = [
        TranscriptSnippet(text="[Music] ♪", start=0.0, duration=2.0),
        TranscriptSnippet(text="-Ooh. -Aww.", start=2.0, duration=1.0),
        TranscriptSnippet(text="-Actual joke here.", start=3.0, duration=2.5),
    ]
    cleaned = clean_snippets(snippets)

    assert len(cleaned) == 1
    assert cleaned[0].text == "Actual joke here."
    assert cleaned[0].start == 3.0
    assert cleaned[0].duration == 2.5
    assert CLEANING_VERSION == "v2"
