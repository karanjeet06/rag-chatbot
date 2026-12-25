# RAG Chatbot

Answers questions from your own documents using LangChain, ChromaDB and OpenAI.

## Setup
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env           # Windows: copy .env.example .env

Add your API key to `.env`, then put .txt, .md or .pdf files in `docs/`.

## Run
    python ingest.py               # add --rebuild after changing docs
    python chat.py                 # terminal
    streamlit run app.py           # web page
