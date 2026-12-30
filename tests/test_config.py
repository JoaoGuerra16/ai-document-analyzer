import pytest
from pydantic import ValidationError

from app.config import Settings


def test_missing_api_key_is_rejected(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="gemini_api_key"):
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
