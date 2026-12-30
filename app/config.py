from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Similarity values depend on the embedding model, so each provider has its own limit.
PROVIDER_DEFAULTS = {
    "gemini": {
        "llm_model": "gemini-3.5-flash-lite",
        "embedding_model": "gemini-embedding-2",
        "min_similarity": 0.55,
    },
    "ollama": {
        "llm_model": "llama3.1:8b",
        "embedding_model": "embeddinggemma",
        "min_similarity": 0.3,
    },
}

# The model each provider answers with. Anthropic only answers: it has no
# embedding models, so it cannot be the PROVIDER that searches.
ANSWER_MODELS = {
    **{name: values["llm_model"] for name, values in PROVIDER_DEFAULTS.items()},
    "anthropic": "claude-opus-5-6",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_ignore_empty=True,
        extra="ignore",
        # Validation errors would otherwise print the API key.
        hide_input_in_errors=True,
    )

    provider: Literal["gemini", "ollama"] = "gemini"
    gemini_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    # When not set, these three use the defaults of the chosen provider.
    llm_model: str = ""
    embedding_model: str = ""
    min_similarity: float | None = Field(default=None, ge=-1, le=1)
    chroma_dir: Path = PROJECT_ROOT / "chroma_data"
    files_dir: Path = PROJECT_ROOT / "pdf_files"
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    retrieval_k: int = Field(default=3, gt=0)
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, gt=0)

    @model_validator(mode="after")
    def complete_provider(self) -> Self:
        if self.provider == "gemini" and self.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY is required when PROVIDER is gemini")
        for name, default in PROVIDER_DEFAULTS[self.provider].items():
            if getattr(self, name) in ("", None):
                setattr(self, name, default)
        return self

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self
