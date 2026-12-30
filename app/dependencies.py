"""Creates and connects the application objects."""

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import Settings
from app.rag.answering import RAGService
from app.rag.ingestion import IngestionService
from app.rag.store import DocumentStore


@lru_cache
def get_settings() -> Settings:
    return Settings()


def create_embeddings(settings: Settings) -> Embeddings:
    if settings.provider == "ollama":
        return OllamaEmbeddings(model=settings.embedding_model)
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, google_api_key=settings.gemini_api_key
    )


def create_llm(settings: Settings) -> BaseChatModel:
    if settings.provider == "ollama":
        return ChatOllama(model=settings.llm_model, temperature=0)
    return ChatGoogleGenerativeAI(
        model=settings.llm_model, google_api_key=settings.gemini_api_key
    )


@lru_cache
def get_store() -> DocumentStore:
    settings = get_settings()
    return DocumentStore(
        create_embeddings(settings), settings.chroma_dir, settings.embedding_model
    )


@lru_cache
def get_ingestion_service() -> IngestionService:
    settings = get_settings()
    return IngestionService(get_store(), settings.chunk_size, settings.chunk_overlap)


@lru_cache
def get_rag_service() -> RAGService:
    settings = get_settings()
    return RAGService(
        create_llm(settings),
        get_store(),
        settings.retrieval_k,
        settings.min_similarity,
    )
