from jiwer import wer, cer
from rouge_score import rouge_scorer
from bert_score import score as bert_score

def evaluate_transcription(hypothesis, reference):
    try:
        return wer(reference, hypothesis), cer(reference, hypothesis)
    except Exception as e:
        print(f"Transcription Eval Error: {e}")
        return None, None

def evaluate_summary_metrics(reference, generated):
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
            "ROUGE-1": None, "ROUGE-2": None, "ROUGE-L": None, "BERTScore F1": None
        }
