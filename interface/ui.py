import gradio as gr
import os
from config.models import ASR_MODELS, CHAT_MODELS
from services.audio_processing import transcribe_audio
from services.summarisation import generate_abstract_summary, generate_soap_summary
from services.evaluation import evaluate_transcription, evaluate_summary_metrics

def handler(audio_path, asr_model_key, chat_model_key, ref_transcript, ref_summary):
    try:
        if not isinstance(audio_path, str) or not os.path.exists(audio_path):
            raise ValueError("Please upload a valid audio file.")
        asr_model = ASR_MODELS[asr_model_key]
        chat_model_id = CHAT_MODELS[chat_model_key]
        transcription = transcribe_audio(audio_path, asr_model)
        abstract = generate_abstract_summary(transcription, chat_model_id)
        soap = generate_soap_summary(transcription, chat_model_id)
        wer_score, cer_score = evaluate_transcription(transcription, ref_transcript) if ref_transcript.strip() else (None, None)
        summary_metrics = evaluate_summary_metrics(ref_summary, abstract) if ref_summary.strip() else {}
        return (
            transcription,
            abstract,
            soap,
            f"{wer_score:.4f}" if wer_score is not None else "N/A",
            f"{cer_score:.4f}" if cer_score is not None else "N/A",
            f"{summary_metrics.get('ROUGE-1', 'N/A'):.4f}" if summary_metrics.get("ROUGE-1") else "N/A",
            f"{summary_metrics.get('ROUGE-2', 'N/A'):.4f}" if summary_metrics.get("ROUGE-2") else "N/A",
            f"{summary_metrics.get('ROUGE-L', 'N/A'):.4f}" if summary_metrics.get("ROUGE-L") else "N/A",
            f"{summary_metrics.get('BERTScore F1', 'N/A'):.4f}" if summary_metrics.get("BERTScore F1") else "N/A"
        )
    except Exception as e:
        print(f"Handler Error: {e}")
        return "Error: " + str(e), "", "", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"

def launch_ui():
    with gr.Blocks() as demo:
        with gr.Row():
            with gr.Column():
                audio_input = gr.Audio(type="filepath", label="Upload Audio File")
                asr_dropdown = gr.Dropdown(choices=list(ASR_MODELS.keys()), value="Whisper V3 (Groq)", label="Select ASR Model")
                chat_dropdown = gr.Dropdown(choices=list(CHAT_MODELS.keys()), value="LLama-3.3 (Groq)", label="Select Chat Model")
                gt_transcript = gr.Textbox(label="Ground Truth Transcription (Optional)", lines=4)
                gt_summary = gr.Textbox(label="Reference Summary (Optional)", lines=4)
                btn = gr.Button("Run Full Pipeline")
            with gr.Column():
                out_transcript = gr.Textbox(label="Transcription", lines=8)
                out_abstract = gr.Textbox(label="Abstract Summary", lines=5)
                out_soap = gr.Textbox(label="SOAP Summary", lines=10)
                gr.Markdown("### ASR Evaluation")
                out_wer = gr.Textbox(label="WER")
                out_cer = gr.Textbox(label="CER")
                gr.Markdown("### Summary Evaluation")
                out_r1 = gr.Textbox(label="ROUGE-1")
                out_r2 = gr.Textbox(label="ROUGE-2")
                out_rl = gr.Textbox(label="ROUGE-L")
                out_bert = gr.Textbox(label="BERTScore F1")
        btn.click(
            fn=handler,
            inputs=[audio_input, asr_dropdown, chat_dropdown, gt_transcript, gt_summary],
            outputs=[out_transcript, out_abstract, out_soap, out_wer, out_cer, out_r1, out_r2, out_rl, out_bert]
        )
    demo.launch(share=True)
