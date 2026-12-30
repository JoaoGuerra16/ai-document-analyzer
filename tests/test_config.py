import pytest
from pydantic import ValidationError

from app.config import Settings
from app.dependencies import create_embeddings, create_llm


def test_missing_api_key_is_rejected(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        Settings(_env_file=None)


def test_overlap_error_does_not_reveal_the_api_key():
    with pytest.raises(ValidationError, match="chunk_overlap") as error:
        Settings(
            _env_file=None,
            gemini_api_key="secret-value",
            chunk_size=100,
            chunk_overlap=100,
        )

    assert "secret-value" not in str(error.value)


@pytest.mark.parametrize(
    ("provider", "key", "llm", "embeddings"),
    [
        ("gemini", "test", "ChatGoogleGenerativeAI", "GoogleGenerativeAIEmbeddings"),
        ("ollama", None, "ChatOllama", "OllamaEmbeddings"),
    ],
)
def test_provider_selects_the_models(provider, key, llm, embeddings):
    settings = Settings(_env_file=None, provider=provider, gemini_api_key=key)

    assert type(create_llm(settings)).__name__ == llm
    assert type(create_embeddings(settings)).__name__ == embeddings


def test_provider_defaults_can_be_overridden():
    settings = Settings(
        _env_file=None, provider="ollama", llm_model="qwen3:8b", min_similarity=0
    )

    assert settings.llm_model == "qwen3:8b"
    assert settings.min_similarity == 0
    assert settings.embedding_model == "embeddinggemma"
