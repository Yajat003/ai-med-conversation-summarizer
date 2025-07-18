from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def generate_abstract_summary(text, model_id, max_tokens=200):
    try:
        prompt = (
            "You are a clinical communication expert assigned to generate an abstract summary..."
            f"Transcription:\n{text}\n\nAbstract Summary:"
        )
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": "You are a responsible medical expert..."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Groq Abstract Summary Error: {e}")
        return "Error generating abstract summary."


def generate_soap_summary(text, model_id, max_tokens=550):
    try:
        prompt = (
            "You are a clinical documentation specialist tasked with generating a SOAP note..."
            f"Transcription:\n{text}\n\nSOAP Summary:"
        )
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": "You are a medical expert trained in SOAP note documentation."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Groq SOAP Summary Error: {e}")
        return "Error generating SOAP summary."
