from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODELS = {
    "gemini": {"llm": "gemini-3.5-flash-lite", "embedding": "gemini-embedding-2"},
    "ollama": {"llm": "llama3.1:8b", "embedding": "embeddinggemma"},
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
    # Empty means the default of the chosen provider.
    llm_model: str = ""
    embedding_model: str = ""
    chroma_dir: Path = PROJECT_ROOT / "chroma_data"
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    retrieval_k: int = Field(default=3, gt=0)
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, gt=0)

    @model_validator(mode="after")
    def complete_provider(self) -> Self:
        if self.provider == "gemini" and self.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY is required when PROVIDER is gemini")
        defaults = DEFAULT_MODELS[self.provider]
        self.llm_model = self.llm_model or defaults["llm"]
        self.embedding_model = self.embedding_model or defaults["embedding"]
        return self

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self
