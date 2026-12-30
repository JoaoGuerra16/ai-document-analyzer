"""Creates and connects the application objects."""

from collections.abc import Callable
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from langchain_anthropic import ChatAnthropic
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import SecretStr

from app.config import ANSWER_MODELS, Settings
from app.ollama_models import list_local_models
from app.provider_models import list_models
from app.rag.answering import RAGService
from app.rag.files import FileStore
from app.rag.ingestion import IngestionService
from app.rag.store import DocumentStore

# Thinking counts towards this limit, so a low one could cut the answer.
ANTHROPIC_MAX_TOKENS = 16_000
# Models that can pass a declined request on to another model.
ANTHROPIC_FALLBACK_MODELS = (
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-opus-5",
    "claude-opus-5-5",
    "claude-opus-5-6",
    "claude-sonnet-5-5",
    "claude-sonnet-5-6",
)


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
    if settings.provider == "anthropic":
        fallbacks = {}
        if settings.llm_model in ANTHROPIC_FALLBACK_MODELS:
            fallbacks = {
                "betas": ["server-side-fallback-2026-07-01"],
                "model_kwargs": {"fallbacks": "default"},
            }
        return ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=ANTHROPIC_MAX_TOKENS,
            **fallbacks,
        )
    if settings.provider == "ollama":
        # Without reasoning=False, thinking models are much slower to answer.
        return ChatOllama(model=settings.llm_model, temperature=0, reasoning=False)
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
def get_file_store() -> FileStore:
    return FileStore(get_settings().files_dir)


@lru_cache
def get_ingestion_service() -> IngestionService:
    settings = get_settings()
    return IngestionService(
        get_store(), get_file_store(), settings.chunk_size, settings.chunk_overlap
    )


@lru_cache
def get_typed_keys() -> dict[str, SecretStr]:
    """Keys typed in the page. Kept in memory only, until the server stops."""
    return {}


def get_current_settings(
    settings: Annotated[Settings, Depends(get_settings)],
    typed_keys: Annotated[dict[str, SecretStr], Depends(get_typed_keys)],
) -> Settings:
    """The settings, with the typed keys in place of the ones in .env."""
    return settings.model_copy(
        update={f"{provider}_api_key": key for provider, key in typed_keys.items()}
    )


def answering_settings(settings: Settings) -> dict[str, Settings]:
    """Return the settings to answer with each provider that can be used.

    Search keeps using the configured provider, so the documents stay the same.
    """
    keys = {
        "gemini": settings.gemini_api_key,
        "anthropic": settings.anthropic_api_key,
    }
    choices = {}
    for provider, model in ANSWER_MODELS.items():
        if provider in keys and keys[provider] is None:
            continue
        if provider == settings.provider:
            model = settings.llm_model
        choices[provider] = settings.model_copy(
            update={"provider": provider, "llm_model": model}
        )
    return choices


# Small, because each entry is only a client for a model the user picked.
@lru_cache(maxsize=8)
def build_rag_service(provider: str, model: str) -> RAGService:
    settings = get_current_settings(get_settings(), get_typed_keys())
    choice = answering_settings(settings)[provider]
    return RAGService(
        create_llm(choice.model_copy(update={"llm_model": model})),
        get_store(),
        settings.retrieval_k,
        settings.min_similarity,
    )


def get_rag_builder() -> Callable[[str, str], RAGService]:
    return build_rag_service


def get_key_saver(
    typed_keys: Annotated[dict[str, SecretStr], Depends(get_typed_keys)],
) -> Callable[[str, SecretStr], None]:
    def save(provider: str, key: SecretStr) -> None:
        typed_keys[provider] = key
        # The cached services still hold the previous key.
        build_rag_service.cache_clear()

    return save


def get_local_models() -> list[str]:
    return list_local_models()


# Failures are not cached, so a provider that was unreachable is asked again.
cached_list_models = lru_cache(maxsize=4)(list_models)


def get_model_lister() -> Callable[[str, SecretStr], list[str]]:
    return cached_list_models
