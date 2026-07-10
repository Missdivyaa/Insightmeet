# AI Video Assistant 🎬

AI Video Assistant (also known as **InsightMeet**) is an AI-powered meeting intelligence tool. Upload audio/video files or paste a YouTube URL to transcribe meetings, generate summaries, extract action items and decisions, and chat with your meeting content using Retrieval-Augmented Generation (RAG).

## Features

- Upload local audio/video files or provide YouTube URLs
- English transcription using OpenAI Whisper (local)
- Hindi & Hinglish transcription using Sarvam AI (translates to English)
- AI-generated meeting titles and summaries (Mistral AI)
- Action item extraction with owners and deadlines
- Key decision extraction
- Open question identification
- RAG-powered chat — ask questions about your meeting transcript
- Streamlit web UI with a CLI fallback

## Tech Stack

| Layer | Technology |
|-------|------------|
| UI | Streamlit |
| Transcription (English) | OpenAI Whisper |
| Transcription (Hinglish) | Sarvam AI |
| LLM | Mistral AI via LangChain |
| Embeddings | Hugging Face (`all-MiniLM-L6-v2`) |
| Vector Store | ChromaDB |
| Audio Processing | pydub, yt-dlp |

## Prerequisites

- **Python 3.10+**
- **FFmpeg** — required for audio conversion and YouTube downloads
  - Windows: `winget install Gyan.FFmpeg` or download from [ffmpeg.org](https://ffmpeg.org/download.html)
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`
- **API Keys**
  - [Mistral AI](https://console.mistral.ai/) — required for summaries, extraction, and RAG chat
  - [Sarvam AI](https://www.sarvam.ai/) — required only for Hinglish transcription

## Project Structure

```
AI Vedio Assistant/
├── app.py                  # Streamlit web UI (recommended entry point)
├── main.py                 # CLI entry point with interactive RAG chat
├── test.py                 # Pipeline test script
├── requirements.txt
├── .env.example
├── core/
│   ├── transcriber.py      # Whisper & Sarvam transcription
│   ├── summarizer.py       # Title & summary generation
│   ├── extractor.py        # Action items, decisions, questions
│   ├── rag_engine.py       # RAG chain for Q&A
│   └── vector_store.py     # ChromaDB vector store
└── utils/
    └── audio_processor.py  # YouTube download, WAV conversion, chunking
```

## Installation

```bash
git clone https://github.com/Missdivyaa/Insightmeet.git
cd Insightmeet

# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

## Environment Variables

Copy the example file and fill in your keys:

```bash
copy .env.example .env        # Windows
# cp .env.example .env        # macOS / Linux
```

```env
MISTRAL_API_KEY=your_mistral_api_key
WHISPER_MODEL=base              # tiny | base | small | medium | large
SARVAM_API_KEY=your_sarvam_key  # only needed for hinglish mode
SARVAM_STT_MODEL=saaras:v2.5
```

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `MISTRAL_API_KEY` | Yes | — | Powers summaries, extraction, and RAG chat |
| `WHISPER_MODEL` | No | `small` | Whisper model size (larger = more accurate, slower) |
| `SARVAM_API_KEY` | Hinglish only | — | Sarvam AI key for Hindi/Hinglish transcription |
| `SARVAM_STT_MODEL` | No | `saaras:v2.5` | Sarvam speech-to-text model |

## Run the Application

### Web UI (recommended)

```bash
streamlit run app.py
```

Opens at **http://localhost:8501** — paste a YouTube URL or local file path in the sidebar, choose a language, and click **Analyse**.

### CLI

```bash
python main.py
```

Prompts for a source URL/path and language, then runs the full pipeline and opens an interactive RAG chat session.

## Usage Notes

- **English mode** uses Whisper locally — no cloud cost for transcription, but the first run downloads the model.
- **Hinglish mode** sends audio to Sarvam AI in ≤25 s chunks (API limit is 30 s per request).
- Long audio is split into **10-minute chunks** before transcription.
- Downloaded YouTube audio is saved to the `downloades/` folder.
- Vector embeddings are persisted in `vector_db/` for RAG retrieval.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ffmpeg not found` | Install FFmpeg and add it to your system PATH |
| `MISTRAL_API_KEY is not set` | Create a `.env` file with your Mistral API key |
| `SARVAM_API_KEY is not set` | Add Sarvam key to `.env`, or switch language to English |
| Whisper model download slow | Use a smaller model: `WHISPER_MODEL=tiny` or `base` |
| Local file not found | Use the full absolute path to the file |

## License

MIT
