# AI Chatbot (RAG over your own documents)

A small retrieval-augmented generation (RAG) chatbot: it loads your PDF/TXT
files, splits them into chunks, embeds them locally, stores them in a
Chroma vector database, and answers questions using only that content.

## Project structure

```
ai_chatbot/
├── data/                          # put your PDF/TXT files here
│   └── README.md
├── logs/                          # app.log written here automatically
├── chroma_db/                     # vector database (created on first ingestion run)
├── src/
│   └── ai_chatbot/
│       ├── config.py              # central paths & settings
│       ├── logger.py              # shared logging setup
│       └── components/
│           ├── data_ingestion.py  # load -> chunk -> embed -> save
│           ├── retriever.py       # search the vector database
│           └── chatbot.py         # retrieval + LLM answer generation
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv Chatbot
   Chatbot\Scripts\activate        # Windows
   # source Chatbot/bin/activate   # macOS/Linux
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Add your documents to `data/` (PDF or TXT files, subfolders OK).

## Usage

Run all commands from the **project root** (the folder containing `src/`),
using module syntax so Python's import paths resolve correctly:

**1. Ingest your documents** (run this whenever you add/change files in `data/`):

```bash
python -m ai_chatbot.components.data_ingestion
```

This will:
- Load every PDF/TXT file in `data/`
- Split them into ~500-character overlapping chunks
- Embed them using a local model (`sentence-transformers/all-MiniLM-L6-v2`, no API key needed)
- Save everything into `chroma_db/`

**2. Test retrieval directly** (optional, useful for debugging):

```bash
python -m ai_chatbot.components.retriever
```

**3. Chat with your documents:**

```bash
python -m ai_chatbot.components.chatbot
```

By default this runs in **context-only mode** — it shows you the most
relevant chunks it found, without generating a natural-language answer.

To get full generated answers, set an OpenAI API key first:

```bash
# Windows (cmd)
set OPENAI_API_KEY=sk-...

# macOS/Linux
export OPENAI_API_KEY=sk-...
```

Then re-run the chatbot command.

## Notes

- Path config lives in `src/ai_chatbot/config.py` — all folders (`data/`,
  `chroma_db/`, `logs/`) are resolved relative to the project root, so
  scripts work no matter what directory you run them from.
- Logs are written to both the console and `logs/app.log`.
- Only files with extractable text will be indexed — scanned/image-only
  PDFs with no text layer will be skipped (OCR is not included).
