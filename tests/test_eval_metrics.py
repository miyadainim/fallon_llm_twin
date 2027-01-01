from src.eval.metrics import score_response


def test_score_response_clean_monologue_passes_all_checks():
    answer = (
        "I love iced coffee in winter. "
        "My hands are freezing, sure. "
        "Still, I refuse to order hot coffee. "
        "It's basically my personality now."
    )
    scores = score_response(answer)

    assert scores["has_first_person"] is True
    assert scores["has_stage_direction"] is False
    assert scores["has_speaker_dash"] is False
    assert scores["sentence_count"] == 4
    assert scores["in_target_length"] is True
    assert scores["word_count"] == len(answer.split())


def test_score_response_flags_stage_directions_and_speaker_dashes():
    answer = "-Welcome to the show! (laughs) [Applause] -Ooh. That was wild."
    scores = score_response(answer)

    assert scores["has_first_person"] is False
    assert scores["has_stage_direction"] is True
    assert scores["has_speaker_dash"] is True
    assert scores["in_target_length"] is False


def test_score_response_handles_empty_string():
    scores = score_response("")

    assert scores == {
        "has_first_person": False,
        "has_stage_direction": False,
        "has_speaker_dash": False,
        "sentence_count": 0,
        "word_count": 0,
        "in_target_length": False,
    }
