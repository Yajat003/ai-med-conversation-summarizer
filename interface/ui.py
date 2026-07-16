import asyncio
import gradio as gr
from config.models import ASR_MODELS, CHAT_MODELS
from pipeline.orchestrator import run_pipeline

def handler(audio_path, asr_model_key, chat_model_key, ref_transcript, ref_summary):
    try:
        if not audio_path:
            raise ValueError("Please upload a valid audio file.")

        result = asyncio.run(run_pipeline(
            audio_path=audio_path,
            asr_model_key=asr_model_key,
            chat_model_key=chat_model_key,
            ref_transcript=ref_transcript,
            ref_summary=ref_summary
        ))

        return (
            result["transcription"],
            result["abstract_summary"],
            result["soap_summary"],
            str(result["wer"]) if result["wer"] is not None else "N/A",
            str(result["cer"]) if result["cer"] is not None else "N/A",
            str(result["rouge_1"]) if result["rouge_1"] is not None else "N/A",
            str(result["rouge_2"]) if result["rouge_2"] is not None else "N/A",
            str(result["rouge_l"]) if result["rouge_l"] is not None else "N/A",
            str(result["bert_score_f1"]) if result["bert_score_f1"] is not None else "N/A",
        )

    except Exception as e:
        print(f"UI Handler Error: {e}")
        return "Error: " + str(e), "", "", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"