import pytest
from pydantic import SecretStr, ValidationError

from app.config import Settings
from app.dependencies import (
    answering_settings,
    create_embeddings,
    create_llm,
    get_current_settings,
)
from app.ollama_models import chat_model_names, is_installed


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


def test_each_provider_answers_with_its_own_model():
    settings = Settings(
        _env_file=None, provider="ollama", gemini_api_key="test", llm_model="custom"
    )

    choices = answering_settings(settings)

    assert choices["ollama"].llm_model == "custom"
    assert choices["gemini"].llm_model == "gemini-3.5-flash-lite"
    # Search does not change with the provider that answers.
    assert choices["gemini"].embedding_model == settings.embedding_model
    assert choices["gemini"].min_similarity == settings.min_similarity


def test_only_local_chat_models_are_listed():
    models = [
        {"name": "b:8b", "capabilities": ["completion", "tools"]},
        {"name": "embed:latest", "capabilities": ["embedding"]},
        {"name": "cloud", "capabilities": ["completion"], "remote_host": "x"},
        {"name": "a:latest"},
    ]

    assert chat_model_names(models) == ["a:latest", "b:8b"]
    assert is_installed("a", ["a:latest"])
    assert not is_installed("c", ["a:latest"])


def test_anthropic_answers_only_with_a_key():
    without = Settings(_env_file=None, provider="ollama")
    typed = get_current_settings(without, {"anthropic": SecretStr("test")})

    assert "anthropic" not in answering_settings(without)
    llm = create_llm(answering_settings(typed)["anthropic"])
    assert type(llm).__name__ == "ChatAnthropic"
    assert llm.model == "claude-opus-5-6"
    # Claude 4.7 and later reject a temperature.
    assert llm.temperature is None


def test_anthropic_cannot_be_the_search_provider():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, provider="anthropic")


def test_fallbacks_are_only_asked_of_models_that_have_them():
    settings = Settings(_env_file=None, provider="ollama", anthropic_api_key="test")
    choice = answering_settings(settings)["anthropic"]

    with_fallbacks = create_llm(choice)
    without = create_llm(choice.model_copy(update={"llm_model": "claude-haiku-5-5"}))

    assert with_fallbacks.model_kwargs == {"fallbacks": "default"}
    assert without.model_kwargs == {}
    assert not without.betas
