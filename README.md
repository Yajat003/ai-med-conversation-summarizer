# AI-Based Medical Conversation Transcription and Summarization

This project is an AI-powered web application that takes **audio recordings of medical conversations**, transcribes them using **OpenAI Whisper**, and generates concise summaries using **groq-api based models**. The UI is powered by **Gradio** for ease of use and interactivity.


## Features

-  Upload medical conversation audio
-  Transcribe using Whisper
-  Summarize with llama-3.3-70b-versatile, llama3-8b-8192 & gemma2-9b-it
-  Evaluate transcription and summary quality (WER, CER, ROUGE, BLEU, BERTScore)
-  Shareable web interface via Gradio


## Setup Instructions

 1. **Clone the Repository**

    ```bash
    git clone https://github.com/your-username/medical-transcription-summarizer.git
    cd medical-transcription-summarizer
    ```
 
 2. **Create a virtual environment:**

    ```bash
    conda create -p virtual_environment_name python==python_version -y
    ```

3. **Activate virtual Environment:**

    ```bash
    conda activate virtual_environment_name 
    ```    

4. **Install required packages:**

    ```bash
    pip install -r requirements.txt
    ```    

5. **Setting up ffmpeg (Windows Instructions)**

-  Download ffmmpeg from: https://www.gyan.dev/ffmpeg/builds/
-  Make sure to download the zip file named: **ffmpeg-git-full.7z** under the **latest git master branch build** section.
-  Extract the zip.
-  Copy the bin folder path: **C:\ffmpeg\bin**
-  Add it to your System Environment Variables → PATH
-  Confirm installation:
    
    ```bash
    ffmpeg -version
    ```     

6. **Create a `.env` file** in the project’s root directory and insert your API keys:

    ```bash
    GROQ_API_KEY=your_groq_api_key
    ```

7. **Start the application:**

    ```bash
    python app.py
    ```
    
    
    
    
    
    
