import re

FIRST_PERSON_RE = re.compile(r"\b(?:I|me|my|I'm|I've|I'll)\b", re.IGNORECASE)
STAGE_DIRECTION_RE = re.compile(
    r"\[.*?\]|\((?:laughs|applause|cheers|groans|music|singing|sighs)\)",
    re.IGNORECASE,
)
SPEAKER_DASH_RE = re.compile(r"(?m)^\s*-|-(?:Ooh|Aww|Oh|Yeah)\b", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")


def score_response(answer: str) -> dict[str, bool | int]:
    """Compute deterministic format/persona checks matching the system prompt."""
    sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(answer) if part.strip()]
    sentence_count = len(sentences)
    word_count = len(answer.split())

    return {
        "has_first_person": bool(FIRST_PERSON_RE.search(answer)),
        "has_stage_direction": bool(STAGE_DIRECTION_RE.search(answer)),
        "has_speaker_dash": bool(SPEAKER_DASH_RE.search(answer)),
        "sentence_count": sentence_count,
        "word_count": word_count,
        "in_target_length": 4 <= sentence_count <= 6,
    }
