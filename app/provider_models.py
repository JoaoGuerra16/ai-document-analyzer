"""Lists the models that an API key gives access to."""

import logging

from anthropic import Anthropic
from google import genai
from google.genai import types
from pydantic import SecretStr

from app.errors import ProviderError

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 10
# Gemini also lists models that cannot answer in text.
NOT_FOR_TEXT = ("audio", "embedding", "image", "live", "tts")


def list_models(provider: str, api_key: SecretStr) -> list[str]:
    fetch = _anthropic_models if provider == "anthropic" else _gemini_models
    try:
        return fetch(api_key.get_secret_value())
    except Exception as e:
        # Only the type: the message of a provider error is not ours to trust.
        logger.warning("Listing %s models failed: %s", provider, type(e).__name__)
        raise ProviderError(
            "The models could not be listed. Check the key and the connection."
        ) from e


def _anthropic_models(api_key: str) -> list[str]:
    client = Anthropic(api_key=api_key, timeout=TIMEOUT_SECONDS, max_retries=0)
    return [model.id for model in client.models.list(limit=100)]


def _gemini_models(api_key: str) -> list[str]:
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=TIMEOUT_SECONDS * 1000),
    )
    return gemini_text_models(client.models.list())


def gemini_text_models(models: list[types.Model]) -> list[str]:
    names = [
        model.name.removeprefix("models/")
        for model in models
        if "generateContent" in (model.supported_actions or [])
    ]
    return [
        name
        for name in names
        if name.startswith("gemini") and not any(word in name for word in NOT_FOR_TEXT)
    ]
