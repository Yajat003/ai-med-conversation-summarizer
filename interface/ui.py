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
            str(result["bleu_score"]) if result["bleu_score"] is not None else "N/A",
        )

    except Exception as e:
        print(f"UI Handler Error: {e}")
        return "Error: " + str(e), "", "", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"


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
                out_bleu = gr.Textbox(label="BLEU Score")
        btn.click(
            fn=handler,
            inputs=[audio_input, asr_dropdown, chat_dropdown, gt_transcript, gt_summary],
            outputs=[out_transcript, out_abstract, out_soap, out_wer, out_cer, out_r1, out_r2, out_rl, out_bert, out_bleu]
        )
    demo.launch(share=True)