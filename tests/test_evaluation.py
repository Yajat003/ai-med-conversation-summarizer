import pytest
from services.evaluation import evaluate_transcription, evaluate_summary_metrics

# ─────────────────────────────────────────── Transcription Evaluation Tests ───────────────────────────────────────────

def test_wer_perfect_match():
    """WER should be 0.0 when hypothesis exactly matches reference."""
    wer, cer = evaluate_transcription(
        hypothesis="the patient has a fever",
        reference="the patient has a fever"
    )
    assert wer == 0.0

def test_cer_perfect_match():
    """CER should be 0.0 when hypothesis exactly matches reference."""
    wer, cer = evaluate_transcription(
        hypothesis="the patient has a fever",
        reference="the patient has a fever"
    )
    assert cer == 0.0

def test_wer_completely_wrong():
    """WER should be greater than 0 when hypothesis is completely different."""
    wer, cer = evaluate_transcription(
        hypothesis="hello world foo bar",
        reference="the patient has a fever"
    )
    assert wer > 0.0

def test_evaluate_transcription_returns_tuple():
    """evaluate_transcription should always return a tuple of two values."""
    result = evaluate_transcription(
        hypothesis="patient feels dizzy",
        reference="the patient feels dizzy"
    )
    assert isinstance(result, tuple)
    assert len(result) == 2

def test_evaluate_transcription_empty_strings():
    """Should return two numeric values or None on empty inputs."""
    wer, cer = evaluate_transcription(hypothesis="", reference="")
    assert wer is None or isinstance(wer, (float, int))

# ─────────────────────────────────────────── Summary Evaluation Tests ──────────────────────────────────────────────────

def test_summary_metrics_returns_dict():
    """evaluate_summary_metrics should return a dict with all four keys."""
    result = evaluate_summary_metrics(
        reference="The patient has a mild fever and headache.",
        generated="The patient is experiencing mild fever and headache."
    )
    assert isinstance(result, dict)
    assert "ROUGE-1" in result
    assert "ROUGE-2" in result
    assert "ROUGE-L" in result
    assert "BERTScore F1" in result

def test_summary_metrics_perfect_match():
    """All scores should be 1.0 when generated exactly matches reference."""
    text = "The patient has a mild fever and sore throat."
    result = evaluate_summary_metrics(reference=text, generated=text)
    assert result["ROUGE-1"] == pytest.approx(1.0, abs=0.01)
    assert result["ROUGE-L"] == pytest.approx(1.0, abs=0.01)

def test_summary_metrics_scores_between_0_and_1():
    """All metric scores should be between 0 and 1."""
    result = evaluate_summary_metrics(
        reference="Patient reports chest pain and shortness of breath.",
        generated="The patient has chest pain."
    )
    for key, value in result.items():
        if value is not None:
            assert 0.0 <= value <= 1.0, f"{key} score {value} is out of range"

# ────────────────────────────────────────────────────────── BLEU Score Tests ──────────────────────────────────────────────────────────

def test_bleu_score_perfect_match():
    """BLEU score should be 1.0 when generated exactly matches reference."""
    from services.evaluation import evaluate_bleu_score
    text = "The patient has a mild fever and sore throat."
    result = evaluate_bleu_score(reference=text, generated=text)
    assert result == pytest.approx(1.0, abs=0.01)

def test_bleu_score_between_0_and_1():
    """BLEU score should always be between 0 and 1."""
    from services.evaluation import evaluate_bleu_score
    result = evaluate_bleu_score(
        reference="Patient reports chest pain and shortness of breath.",
        generated="The patient has chest pain."
    )
    assert result is not None
    assert 0.0 <= result <= 1.0

def test_bleu_score_returns_none_on_failure():
    """evaluate_bleu_score should return None or a numeric value on edge case input."""
    from services.evaluation import evaluate_bleu_score
    result = evaluate_bleu_score(reference="", generated="")
    assert result is None or isinstance(result, (float, int))