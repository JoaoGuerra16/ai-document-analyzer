import pytest
from google.genai import types
from pydantic import SecretStr

from app import provider_models
from app.errors import ProviderError


def test_only_gemini_models_that_answer_in_text_are_listed():
    def model(name, action="generateContent"):
        return types.Model(name=f"models/{name}", supported_actions=[action])

    models = [
        model("gemini-3.5-flash-lite"),
        model("gemini-embedding-2", "embedContent"),
        model("gemini-3.5-flash-image"),
        model("gemini-3.5-flash-tts"),
        model("gemma-4"),
    ]

    assert provider_models.gemini_text_models(models) == ["gemini-3.5-flash-lite"]


def test_listing_failure_does_not_reveal_the_key(monkeypatch, caplog):
    def fail(api_key):
        raise ValueError(f"rejected {api_key}")

    monkeypatch.setattr(provider_models, "_anthropic_models", fail)

    with pytest.raises(ProviderError) as error:
        provider_models.list_models("anthropic", SecretStr("secret-value"))

    assert "secret-value" not in str(error.value)
    assert "secret-value" not in caplog.text
