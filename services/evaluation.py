from jiwer import wer, cer
from rouge_score import rouge_scorer
from bert_score import score as bert_score

def evaluate_transcription(hypothesis: str, reference: str) -> tuple:
    """
    Computes WER and CER between the hypothesis and reference transcripts.

    Parameters:
        hypothesis (str): The model-generated transcription.
        reference (str): The ground truth transcription.

    Returns:
        tuple: (WER score, CER score), or (None, None) if evaluation fails.
    """
    try:
        return wer(reference, hypothesis), cer(reference, hypothesis)
    except Exception as e:
        print(f"Transcription Eval Error: {e}")
        return None, None


def evaluate_summary_metrics(reference: str, generated: str) -> dict:
    """
    Computes ROUGE and BERTScore metrics between generated and reference summaries.

    Parameters:
        reference (str): The human-written reference summary.
        generated (str): The model-generated summary.

    Returns:
        dict: ROUGE-1, ROUGE-2, ROUGE-L, and BERTScore F1 scores.
    """
    try:
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        rouge_scores = scorer.score(reference, generated)
        _, _, F1 = bert_score([generated], [reference], lang="en", verbose=False)
        return {
            "ROUGE-1": rouge_scores["rouge1"].fmeasure,
            "ROUGE-2": rouge_scores["rouge2"].fmeasure,
            "ROUGE-L": rouge_scores["rougeL"].fmeasure,
            "BERTScore F1": F1[0].item()
        }
    except Exception as e:
        print(f"Summary Eval Error: {e}")
        return {
            "ROUGE-1": None, "ROUGE-2": None,
            "ROUGE-L": None, "BERTScore F1": None
        }