import pytest
from unittest.mock import patch, AsyncMock

# ─────────────────────────────────────────────── Pipeline Orchestrator Tests ───────────────────────────────────────────────

@patch("pipeline.orchestrator.generate_soap_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.generate_abstract_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.transcribe_audio")
def test_pipeline_returns_all_keys(mock_transcribe, mock_abstract, mock_soap):
    """run_pipeline should return a dict with all expected keys."""
    import asyncio

    mock_transcribe.return_value = "Patient has a fever."
    mock_abstract.return_value = "Abstract: Patient has fever."
    mock_soap.return_value = "S: Fever\nO: Temp 101\nA: Viral\nP: Rest"

    from pipeline.orchestrator import run_pipeline

    result = asyncio.run(run_pipeline(
        audio_path="fake/path.mp3",
        asr_model_key="Whisper V3 (Groq)",
        chat_model_key="LLama-3.3 (Groq)"
    ))

    expected_keys = [
        "transcription", "abstract_summary", "soap_summary",
        "wer", "cer", "rouge_1", "rouge_2", "rouge_l", "bert_score_f1"
    ]
    for key in expected_keys:
        assert key in result, f"Missing key: {key}"


@patch("pipeline.orchestrator.generate_soap_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.generate_abstract_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.transcribe_audio")
def test_pipeline_metrics_none_without_references(mock_transcribe, mock_abstract, mock_soap):
    """All metric scores should be None when no reference inputs are provided."""
    import asyncio

    mock_transcribe.return_value = "Patient has a fever."
    mock_abstract.return_value = "Abstract: Patient has fever."
    mock_soap.return_value = "S: Fever\nO: Temp 101\nA: Viral\nP: Rest"

    from pipeline.orchestrator import run_pipeline

    result = asyncio.run(run_pipeline(
        audio_path="fake/path.mp3",
        asr_model_key="Whisper V3 (Groq)",
        chat_model_key="LLama-3.3 (Groq)",
        ref_transcript="",
        ref_summary=""
    ))

    assert result["wer"] is None
    assert result["cer"] is None
    assert result["rouge_1"] is None
    assert result["rouge_2"] is None
    assert result["rouge_l"] is None
    assert result["bert_score_f1"] is None


@patch("pipeline.orchestrator.generate_soap_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.generate_abstract_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.transcribe_audio")
def test_pipeline_transcription_passed_to_summaries(mock_transcribe, mock_abstract, mock_soap):
    """Transcription output should be passed as input to both summary functions."""
    import asyncio

    mock_transcribe.return_value = "Patient has a fever."
    mock_abstract.return_value = "Abstract summary."
    mock_soap.return_value = "SOAP note."

    from pipeline.orchestrator import run_pipeline

    asyncio.run(run_pipeline(
        audio_path="fake/path.mp3",
        asr_model_key="Whisper V3 (Groq)",
        chat_model_key="LLama-3.3 (Groq)"
    ))

    # Both summary functions should have received the transcription as first arg
    mock_abstract.assert_called_once()
    mock_soap.assert_called_once()
    assert mock_abstract.call_args[0][0] == "Patient has a fever."
    assert mock_soap.call_args[0][0] == "Patient has a fever."


@patch("pipeline.orchestrator.generate_soap_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.generate_abstract_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.transcribe_audio")
def test_pipeline_with_references_returns_metrics(mock_transcribe, mock_abstract, mock_soap):
    """Metric scores should be floats when reference inputs are provided."""
    import asyncio

    mock_transcribe.return_value = "The patient has a fever."
    mock_abstract.return_value = "The patient has a fever."
    mock_soap.return_value = "S: Fever\nO: Temp 101\nA: Viral\nP: Rest"

    from pipeline.orchestrator import run_pipeline

    result = asyncio.run(run_pipeline(
        audio_path="fake/path.mp3",
        asr_model_key="Whisper V3 (Groq)",
        chat_model_key="LLama-3.3 (Groq)",
        ref_transcript="The patient has a fever.",
        ref_summary="The patient has a fever."
    ))

    assert isinstance(result["wer"], float)
    assert isinstance(result["cer"], float)
    assert isinstance(result["rouge_1"], float)
    assert isinstance(result["bert_score_f1"], float)


@patch("pipeline.orchestrator.generate_soap_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.generate_abstract_summary", new_callable=AsyncMock)
@patch("pipeline.orchestrator.transcribe_audio")
def test_pipeline_invalid_model_key_raises(mock_transcribe, mock_abstract, mock_soap):
    """run_pipeline should raise KeyError on an invalid model key."""
    import asyncio

    from pipeline.orchestrator import run_pipeline

    with pytest.raises(KeyError):
        asyncio.run(run_pipeline(
            audio_path="fake/path.mp3",
            asr_model_key="NonExistentModel",
            chat_model_key="LLama-3.3 (Groq)"
        ))