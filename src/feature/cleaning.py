import re
from src.collection.schemas import TranscriptSnippet

CLEANING_VERSION = "v2"

def clean_snippet_text(text:str):
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("♪", "").replace("\n", " ")
    AUDIENCE_REACTION_RE = re.compile(
    r"(?:^|\s)-+(?:ooh|aww|ohh|whoa|whoo)[.!]*(?=\s|$)",
    re.IGNORECASE,
)
    SPEAKER_DASH_RE = re.compile(r"(?:^|\s)-+")

    # inside clean_snippet_text(text):
    text = AUDIENCE_REACTION_RE.sub(" ", text)
    text = SPEAKER_DASH_RE.sub(" ", text)

    return " ".join(text.split())

def clean_snippets(snippets: list[TranscriptSnippet]):
    final =[]
    for text in snippets:
        cleaned_text = clean_snippet_text(text.text)
        if cleaned_text != "":
            snippet = TranscriptSnippet(
                text= cleaned_text,
                start= text.start,
                duration= text.duration
            )
            final.append(snippet)
    return final