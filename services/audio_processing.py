import os
from groq import Groq
from core.clients import groq_client
from utils.compress import MAX_SIZE_MB, compress_audio

def transcribe_audio(audio_path: str, model_id: str) -> str:
    """
    Transcribes an audio file using Groq-based ASR.
    Compresses the audio first if it exceeds the 25MB size limit.

    Parameters:
        audio_path (str): Path to the audio file.
        model_id (str): Groq ASR model ID.

    Returns:
        str: Transcribed text, or an error message if transcription fails.
    """
    try:
        file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
        if file_size_mb > MAX_SIZE_MB:
            print(f"Original file size is {file_size_mb:.2f} MB. Compressing...")
            audio_path = compress_audio(audio_path)

        with open(audio_path, "rb") as f:
            transcription = groq_client.audio.transcriptions.create(
                file=f,
                model=model_id,
                language="en",
                temperature=0.0,
                response_format="verbose_json",
                timestamp_granularities=["segment"]
            )
        return transcription.text or "[No transcription text found]"

    except Exception as e:
        print(f"Groq ASR Error: {e}")
        return f"Error: {e}"