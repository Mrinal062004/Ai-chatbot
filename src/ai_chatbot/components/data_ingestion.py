"""
Data Ingestion
--------------
Loads PDF/TXT files from the data folder, splits them into chunks,
embeds them, and saves them into a local Chroma vector database so
the chatbot can search over them later.

Run directly:
    python -m ai_chatbot.components.data_ingestion
"""

import os
import sys

# Allow running this file directly (python data_ingestion.py) as well as
# as a module (python -m ai_chatbot.components.data_ingestion)
if __name__ == "__main__" and __package__ is None:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from ai_chatbot import config
from ai_chatbot.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    """
    Handles loading documents, splitting them into chunks,
    and saving them into a vector database for the chatbot to search.
    """

    def __init__(self):
        self.data_folder = config.DATA_FOLDER
        self.db_folder = config.DB_FOLDER
        self.chunk_size = config.CHUNK_SIZE
        self.chunk_overlap = config.CHUNK_OVERLAP
        self.embedding_model = config.EMBEDDING_MODEL

    def load_documents(self):
        """Reads all PDF and text files from the data folder."""
        logger.info("Loading documents from: %s", self.data_folder)

        documents = []

        pdf_loader = DirectoryLoader(self.data_folder, glob="**/*.pdf", loader_cls=PyPDFLoader)
        documents += pdf_loader.load()

        txt_loader = DirectoryLoader(
            self.data_folder,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        documents += txt_loader.load()

        logger.info("Loaded %d document(s)", len(documents))
        return documents

    def split_into_chunks(self, documents):
        """Breaks documents into smaller overlapping chunks."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = splitter.split_documents(documents)

        # Drop any chunks that are empty/whitespace-only -- these produce
        # empty embeddings and crash Chroma's upsert step.
        chunks = [c for c in chunks if c.page_content and c.page_content.strip()]

        logger.info("Split into %d usable chunk(s)", len(chunks))
        return chunks

    def save_to_vector_database(self, chunks):
        """Converts chunks into embeddings and saves them to Chroma."""
        if not chunks:
            logger.error(
                "No chunks to embed. Check that your files in '%s' contain "
                "extractable text (e.g. not scanned/image-only PDFs).",
                self.data_folder,
            )
            return

        logger.info("Loading embedding model: %s (first run may download the model)", self.embedding_model)
        embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)

        # Sanity check: confirm the embedding model actually returns vectors
        # before handing everything to Chroma.
        sample_vector = embeddings.embed_query(chunks[0].page_content)
        if not sample_vector:
            logger.error("Embedding model returned an empty vector. Aborting.")
            return
        logger.info("Embedding model OK (vector size: %d)", len(sample_vector))

        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=self.db_folder,
        )
        vector_db.persist()

        logger.info("Vector database saved to: %s", self.db_folder)

    def run(self):
        """Runs the full ingestion process step by step."""
        if not os.path.exists(self.data_folder) or len(os.listdir(self.data_folder)) == 0:
            logger.warning(
                "No files found in '%s'. Please add PDF or TXT files first.",
                self.data_folder,
            )
            return

        documents = self.load_documents()
        if not documents:
            logger.warning("No documents could be loaded. Check file formats/permissions.")
            return

        chunks = self.split_into_chunks(documents)
        self.save_to_vector_database(chunks)

        logger.info("Done! Your documents are now ready to be searched.")


if __name__ == "__main__":
    ingestion = DataIngestion()
    ingestion.run()
