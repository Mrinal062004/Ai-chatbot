# Data folder

Put your `.pdf` and `.txt` files here (subfolders are fine too).

Then run ingestion from the project root:

```bash
python -m ai_chatbot.components.data_ingestion
```

This will read every PDF/TXT file in this folder, split it into chunks,
and save it into the `chroma_db/` vector database at the project root.
