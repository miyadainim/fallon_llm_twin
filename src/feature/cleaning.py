import re
from src.collection.schemas import TranscriptSnippet

def clean_snippet_text(text:str):
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("♪", "").replace("\n", " ")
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