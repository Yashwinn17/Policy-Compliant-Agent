"""
LLM Provider Factory — Day 5: Same as Day 4, unchanged.
Supports both chat LLMs and embedding models.
"""

import os
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings

load_dotenv()


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.1,
) -> BaseChatModel:
    provider = provider or os.getenv("LLM_PROVIDER", "ollama")

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model or os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
            num_ctx=8192,
            num_predict=2048,
        )
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key or api_key == "your-gemini-key-here":
            raise ValueError("Set GOOGLE_API_KEY in .env")
        return ChatGoogleGenerativeAI(
            model=model or os.getenv("LLM_MODEL", "gemini-3.1-flash-lite-preview"),
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=4096,
        )
    raise ValueError(f"Unknown provider '{provider}'.")


def get_embeddings(provider: str | None = None) -> Embeddings:
    provider = provider or os.getenv("EMBEDDING_PROVIDER", "gemini")

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key or api_key == "your-gemini-key-here":
            raise ValueError("Set GOOGLE_API_KEY in .env")
        return GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
        )
    elif provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            model="llama3.1:8b",
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    raise ValueError(f"Unknown embedding provider '{provider}'.")
