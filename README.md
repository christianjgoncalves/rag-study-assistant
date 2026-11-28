# RAG Study Assistant

A command-line assistant that answers questions about a PDF using
Retrieval-Augmented Generation (RAG). The CLI and prompt are in Portuguese.

## How it works

PDF → chunks → embeddings (`sentence-transformers`) → FAISS index →
top 3 relevant chunks for each question → Gemini → answer.

## Setup

```bash
git clone <your-repo-url>
cd <repo-folder>

python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

pip install -r requirements.txt
cp .env.example .env          # then add your Gemini API key
```

You can get a key at [Google AI Studio](https://aistudio.google.com/apikey).

## Usage

```bash
python main.py
```

Enter the path to a PDF, ask your questions, and type `sair` to quit.
The first run downloads the embedding model, so it takes a bit longer.

## Stack

Python, pypdf, sentence-transformers, FAISS, Gemini API (google-genai)