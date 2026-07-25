import pytest
from unittest.mock import MagicMock, patch

# ──────────────────────────────────────────────────── Abstract Summary Tests ────────────────────────────────────────────────────

@patch("services.summarisation.groq_client")
def test_abstract_summary_returns_string(mock_client):
    """generate_abstract_summary should return a non-empty string."""
    from services.summarisation import generate_abstract_summary
    import asyncio

    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="Patient has mild fever."))]
    )

    result = asyncio.run(generate_abstract_summary(
        text="Doctor: How are you? Patient: I have a fever.",
        model_id="llama-3.3-70b-versatile"
    ))

    assert isinstance(result, str)
    assert len(result) > 0

@patch("services.summarisation.groq_client")
def test_abstract_summary_strips_whitespace(mock_client):
    """generate_abstract_summary should strip leading/trailing whitespace."""
    from services.summarisation import generate_abstract_summary
    import asyncio

    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="  Patient has mild fever.  "))]
    )

    result = asyncio.run(generate_abstract_summary(
        text="Doctor: How are you? Patient: I have a fever.",
        model_id="llama-3.3-70b-versatile"
    ))

    assert result == "Patient has mild fever."

@patch("services.summarisation.groq_client")
def test_abstract_summary_groq_failure(mock_client):
    """generate_abstract_summary should return error string if Groq call fails."""
    from services.summarisation import generate_abstract_summary
    import asyncio

    mock_client.chat.completions.create.side_effect = Exception("Groq API down")

    result = asyncio.run(generate_abstract_summary(
        text="Some transcription text.",
        model_id="llama-3.3-70b-versatile"
    ))

    assert "Error" in result

# ──────────────────────────────────────────────────── SOAP Summary Tests ────────────────────────────────────────────────────────

@patch("services.summarisation.groq_client")
def test_soap_summary_returns_string(mock_client):
    """generate_soap_summary should return a non-empty string."""
    from services.summarisation import generate_soap_summary
    import asyncio

    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="S: Fever\nO: Temp 101\nA: Viral\nP: Rest"))]
    )

    result = asyncio.run(generate_soap_summary(
        text="Doctor: How are you? Patient: I have a fever.",
        model_id="llama-3.3-70b-versatile"
    ))

    assert isinstance(result, str)
    assert len(result) > 0

@patch("services.summarisation.groq_client")
def test_soap_summary_strips_whitespace(mock_client):
    """generate_soap_summary should strip leading/trailing whitespace."""
    from services.summarisation import generate_soap_summary
    import asyncio

    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="  S: Fever\nO: Temp 101  "))]
    )

    result = asyncio.run(generate_soap_summary(
        text="Doctor: How are you? Patient: I have a fever.",
        model_id="llama-3.3-70b-versatile"
    ))

    assert result == "S: Fever\nO: Temp 101"

@patch("services.summarisation.groq_client")
def test_soap_summary_groq_failure(mock_client):
    """generate_soap_summary should return error string if Groq call fails."""
    from services.summarisation import generate_soap_summary
    import asyncio

    mock_client.chat.completions.create.side_effect = Exception("Groq API down")

    result = asyncio.run(generate_soap_summary(
        text="Some transcription text.",
        model_id="llama-3.3-70b-versatile"
    ))

    assert "Error" in result