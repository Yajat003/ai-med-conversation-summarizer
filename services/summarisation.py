from core.clients import groq_client

async def generate_abstract_summary(text: str, model_id: str, max_tokens: int = 200) -> str:
    """
    Generates a concise abstract summary of the transcribed medical conversation.

    Parameters:
        text (str): The transcribed conversation text.
        model_id (str): Groq chat model ID.
        max_tokens (int): Maximum tokens for the response.

    Returns:
        str: Abstract summary, or an error message if generation fails.
    """
    try:
        prompt = (
            "You are a clinical communication expert assigned to generate an abstract summary..."
            f"Transcription:\n{text}\n\nAbstract Summary:"
        )
        response = groq_client.chat.completions.create(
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


async def generate_soap_summary(text: str, model_id: str, max_tokens: int = 550) -> str:
    """
    Generates a structured SOAP note from the transcribed medical conversation.

    Parameters:
        text (str): The transcribed conversation text.
        model_id (str): Groq chat model ID.
        max_tokens (int): Maximum tokens for the response.

    Returns:
        str: SOAP note, or an error message if generation fails.
    """
    try:
        prompt = (
            "You are a clinical documentation specialist tasked with generating a SOAP note..."
            f"Transcription:\n{text}\n\nSOAP Summary:"
        )
        response = groq_client.chat.completions.create(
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


