"""
Chatbot
-------
Combines the Retriever (search over your documents) with an LLM to answer
questions using retrieval-augmented generation (RAG).

LLM provider (checked in this order):
  1. Ollama (free, local, no API key) - used automatically if a local
     Ollama server is running. Install from https://ollama.com, then:
         ollama pull llama3.2
         ollama serve            (usually starts automatically)
  2. OpenAI - used if OPENAI_API_KEY is set in the environment.
  3. Context-only fallback - if neither is available, just shows the
     most relevant chunks it found (no external calls, no API key needed).
"""

import os
import sys

if __name__ == "__main__" and __package__ is None:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from ai_chatbot import config
from ai_chatbot.components.retriever import Retriever
from ai_chatbot.logger import get_logger

logger = get_logger(__name__)


PROMPT_TEMPLATE = """You are a helpful assistant. Use ONLY the context below to
answer the question. If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {question}

Answer:"""


class ChatBot:
    def __init__(self):
        self.retriever = Retriever()
        self.llm = self._init_llm()

    def _init_llm(self):
        # 1. Try Ollama first (free, local, no API key required)
        ollama_llm = self._try_ollama()
        if ollama_llm is not None:
            return ollama_llm

        # 2. Fall back to OpenAI if a key is set
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            try:
                from langchain_openai import ChatOpenAI
                logger.info("OPENAI_API_KEY found. Using ChatOpenAI for answer generation.")
                return ChatOpenAI(model="gpt-4o-mini", temperature=0)
            except ImportError:
                logger.error(
                    "langchain-openai is not installed. Run: pip install langchain-openai"
                )

        # 3. No LLM available
        logger.warning(
            "No LLM available (Ollama not reachable, no OPENAI_API_KEY set). "
            "Running in context-only mode. See the module docstring for setup options."
        )
        return None

    def _try_ollama(self):
        """Return a ChatOllama instance if a local Ollama server is reachable, else None."""
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            logger.info(
                "langchain-ollama not installed. Run: pip install langchain-ollama "
                "to enable free local LLM answers via Ollama."
            )
            return None

        import urllib.request

        try:
            urllib.request.urlopen(config.OLLAMA_BASE_URL, timeout=2)
        except Exception:
            logger.info(
                "Ollama server not reachable at %s. Install from https://ollama.com, "
                "run 'ollama pull %s', and make sure Ollama is running.",
                config.OLLAMA_BASE_URL,
                config.OLLAMA_MODEL,
            )
            return None

        logger.info("Ollama server found. Using model '%s' for answer generation.", config.OLLAMA_MODEL)
        return ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0)

    def ask(self, question: str) -> str:
        docs = self.retriever.search(question)

        if not docs:
            return "I couldn't find anything relevant in the documents to answer that."

        context = "\n\n".join(d.page_content for d in docs)

        if self.llm is None:
            # Context-only fallback: just surface what was retrieved.
            preview = context[:1000]
            return (
                "(No LLM configured — showing raw retrieved context instead)\n\n"
                f"{preview}"
            )

        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        response = self.llm.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)


if __name__ == "__main__":
    bot = ChatBot()
    print("AI Chatbot ready. Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        answer = bot.ask(user_input)
        print(f"\nBot: {answer}\n")