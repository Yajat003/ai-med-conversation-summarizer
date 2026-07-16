import os
import shutil
import tempfile
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from api.schemas.responses import PipelineResponse
from pipeline.orchestrator import run_pipeline

router = APIRouter()

@router.post("/transcribe", response_model=PipelineResponse)
async def transcribe(
    audio_file: UploadFile = File(...),
    asr_model_key: str = Form(default="Whisper V3 (Groq)"),
    chat_model_key: str = Form(default="LLama-3.3 (Groq)"),
    ref_transcript: str = Form(default=""),
    ref_summary: str = Form(default="")
):
    """
    Accepts an audio file and runs the full pipeline:
    transcription → abstract summary + SOAP note (concurrent) → optional evaluation.
    """
    try:
        suffix = os.path.splitext(audio_file.filename)[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(audio_file.file, tmp)
            tmp_path = tmp.name

        result = await run_pipeline(
            audio_path=tmp_path,
            asr_model_key=asr_model_key,
            chat_model_key=chat_model_key,
            ref_transcript=ref_transcript,
            ref_summary=ref_summary
        )
        return PipelineResponse(**result)

    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Invalid model key: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            os.remove(tmp_path)