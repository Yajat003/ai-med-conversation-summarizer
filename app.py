from fastapi import FastAPI
from api.routes.transcription import router as transcription_router

app = FastAPI(
    title="AI Medical Conversation Summarizer",
    description="Transcribes medical audio conversations and generates clinical summaries.",
    version="2.0.0"
)

app.include_router(transcription_router, prefix="/api/v1", tags=["Transcription"])

@app.get("/")
def root():
    return {"status": "running", "message": "AI Med Conversation Summarizer API is live."}