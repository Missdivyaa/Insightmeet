# InsightMeet 🎙️

InsightMeet is an AI-powered meeting assistant that transcribes meetings, generates summaries, extracts action items, identifies key decisions, and enables users to chat with meeting content using Retrieval-Augmented Generation (RAG).

## Features

* Upload audio/video files or provide YouTube URLs
* English transcription using Whisper
* Hindi & Hinglish transcription using Sarvam AI
* AI-generated meeting summaries
* Action item extraction
* Decision extraction
* Open question identification
* Chat with meeting content using RAG
* Export reports as PDF or TXT

## Tech Stack

* Python
* Streamlit
* Whisper
* Sarvam AI
* Mistral AI
* LangChain
* ChromaDB
* Hugging Face Embeddings

## Installation

```bash
git clone https://github.com/Missdivyaa/Insightmeet.git
cd Insightmeet

uv venv
.venv\Scripts\activate

pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file:

```env
MISTRAL_API_KEY=your_api_key
WHISPER_MODEL=base
SARVAM_API_KEY=your_api_key
SARVAM_STT_MODEL=your_model_name
```

## Run Application

```bash
streamlit run main.py
```


