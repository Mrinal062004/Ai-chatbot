"""
Central configuration for the AI Chatbot project.
Keeping paths and settings here means every module (ingestion, retriever,
chatbot) refers to the same folders no matter where you run the scripts from.
"""

import os

# --- Base paths (all relative to this file's location, NOT the current
#     working directory, so scripts work no matter where you call them from)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))              # .../src/ai_chatbot
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))  # project root

DATA_FOLDER = os.path.join(PROJECT_ROOT, "data")
DB_FOLDER = os.path.join(PROJECT_ROOT, "chroma_db")
LOGS_FOLDER = os.path.join(PROJECT_ROOT, "logs")

os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(DB_FOLDER, exist_ok=True)
os.makedirs(LOGS_FOLDER, exist_ok=True)

# --- Chunking settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# --- Embedding model (runs locally via sentence-transformers, no API key needed)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Retrieval settings
TOP_K_RESULTS = 4
# --- LLM settings
# Ollama runs locally and needs no API key. Install from https://ollama.com,
# then pull a model, e.g.:  ollama pull llama3.2
OLLAMA_MODEL = "llama3.2"
OLLAMA_BASE_URL = "http://localhost:11434"
