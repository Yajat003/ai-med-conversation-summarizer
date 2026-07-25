from pydantic import BaseModel
from typing import Optional

class PipelineResponse(BaseModel):
    transcription: str
    abstract_summary: str
    soap_summary: str
    wer: Optional[float] = None
    cer: Optional[float] = None
    rouge_1: Optional[float] = None
    rouge_2: Optional[float] = None
    rouge_l: Optional[float] = None
    bert_score_f1: Optional[float] = None
    bleu_score: Optional[float] = None