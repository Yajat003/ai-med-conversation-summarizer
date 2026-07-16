from pydantic import BaseModel

class PipelineRequest(BaseModel):
    asr_model_key: str = "Whisper V3 (Groq)"
    chat_model_key: str = "LLama-3.3 (Groq)"
    ref_transcript: str = ""
    ref_summary: str = ""