import asyncio
from config.models import ASR_MODELS, CHAT_MODELS
from services.audio_processing import transcribe_audio
from services.summarisation import generate_abstract_summary, generate_soap_summary
from services.evaluation import evaluate_transcription, evaluate_summary_metrics, evaluate_bleu_score


async def run_pipeline(
    audio_path: str,
    asr_model_key: str,
    chat_model_key: str,
    ref_transcript: str = "",
    ref_summary: str = ""
) -> dict:
    """
    Runs the full medical conversation processing pipeline.

    Steps:
        1. Transcribe audio using the selected ASR model.
        2. Generate Abstract Summary and SOAP Note concurrently.
        3. Optionally evaluate transcription quality (if ref_transcript provided).
        4. Optionally evaluate summary quality (if ref_summary provided).
        5. Optionally compute BLEU score (if ref_summary provided).

    Parameters:
        audio_path (str): Path to the uploaded audio file.
        asr_model_key (str): Human-readable ASR model key from ASR_MODELS.
        chat_model_key (str): Human-readable chat model key from CHAT_MODELS.
        ref_transcript (str): Optional ground truth transcript for evaluation.
        ref_summary (str): Optional reference summary for evaluation.

    Returns:
        dict: A structured result containing transcription, summaries, and metrics.
    """
    asr_model_id = ASR_MODELS[asr_model_key]
    chat_model_id = CHAT_MODELS[chat_model_key]

    # Step 1 — Transcription
    transcription = transcribe_audio(audio_path, asr_model_id)

    # Step 2 — Abstract + SOAP run concurrently
    abstract, soap = await asyncio.gather(
        generate_abstract_summary(transcription, chat_model_id),
        generate_soap_summary(transcription, chat_model_id)
    )

    # Step 3 — Transcription Evaluation (optional)
    if ref_transcript.strip():
        wer_score, cer_score = evaluate_transcription(transcription, ref_transcript)
    else:
        wer_score, cer_score = None, None

    # Step 4 — Summary Evaluation (optional)
    if ref_summary.strip():
        summary_metrics = evaluate_summary_metrics(ref_summary, abstract)
        bleu = evaluate_bleu_score(ref_summary, abstract)
    else:
        summary_metrics = {}
        bleu = None

    return {
        "transcription": transcription,
        "abstract_summary": abstract,
        "soap_summary": soap,
        "wer": round(wer_score, 4) if wer_score is not None else None,
        "cer": round(cer_score, 4) if cer_score is not None else None,
        "rouge_1": round(summary_metrics.get("ROUGE-1"), 4) if summary_metrics.get("ROUGE-1") else None,
        "rouge_2": round(summary_metrics.get("ROUGE-2"), 4) if summary_metrics.get("ROUGE-2") else None,
        "rouge_l": round(summary_metrics.get("ROUGE-L"), 4) if summary_metrics.get("ROUGE-L") else None,
        "bert_score_f1": round(summary_metrics.get("BERTScore F1"), 4) if summary_metrics.get("BERTScore F1") else None,
        "bleu_score": round(bleu, 4) if bleu is not None else None,
    }