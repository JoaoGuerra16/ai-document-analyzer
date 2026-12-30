"""Finds the chat models installed in the local Ollama."""

import json
import logging
import os
from urllib.request import urlopen

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1:11434"


def list_local_models() -> list[str]:
    """Return the names of the local chat models, or none if Ollama is not running."""
    host = os.environ.get("OLLAMA_HOST") or DEFAULT_HOST
    if "://" not in host:
        host = f"http://{host}"
    try:
        with urlopen(f"{host}/api/tags", timeout=2) as response:
            models = json.load(response)["models"]
    except (OSError, ValueError, KeyError):
        logger.warning("The Ollama models could not be listed")
        return []
    return chat_model_names(models)


def chat_model_names(models: list[dict]) -> list[str]:
    """Leave out embedding models and the ones that run in the Ollama cloud."""
    return sorted(
        model["name"]
        for model in models
        if "completion" in model.get("capabilities", ["completion"])
        and not model.get("remote_host")
    )


def is_installed(name: str, installed: list[str]) -> bool:
    return name in installed or f"{name}:latest" in installed
