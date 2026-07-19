"""
Retriever
---------
Loads the existing Chroma vector database and searches it for chunks
relevant to a user's question.
"""

import os
import sys

if __name__ == "__main__" and __package__ is None:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from ai_chatbot import config
from ai_chatbot.logger import get_logger

logger = get_logger(__name__)


class Retriever:
    """Wraps a persisted Chroma vector store for similarity search."""

    def __init__(self):
        self.db_folder = config.DB_FOLDER
        self.embedding_model = config.EMBEDDING_MODEL
        self.top_k = config.TOP_K_RESULTS
        self._vector_db = None

    def _load_db(self):
        if self._vector_db is not None:
            return self._vector_db

        if not os.path.exists(self.db_folder) or not os.listdir(self.db_folder):
            raise FileNotFoundError(
                f"No vector database found at '{self.db_folder}'. "
                "Run data_ingestion.py first."
            )

        logger.info("Loading vector database from: %s", self.db_folder)
        embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        self._vector_db = Chroma(
            persist_directory=self.db_folder,
            embedding_function=embeddings,
        )
        return self._vector_db

    def search(self, query: str, k: int = None):
        """Return the top-k most relevant chunks for a query."""
        db = self._load_db()
        k = k or self.top_k
        logger.info("Searching for: %r (top %d)", query, k)
        results = db.similarity_search(query, k=k)
        logger.info("Found %d result(s)", len(results))
        return results


if __name__ == "__main__":
    retriever = Retriever()
    question = input("Enter a test query: ")
    for i, doc in enumerate(retriever.search(question), start=1):
        source = doc.metadata.get("source", "unknown")
        print(f"\n--- Result {i} (source: {source}) ---")
        print(doc.page_content[:500])
