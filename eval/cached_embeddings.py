import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

T = TypeVar("T")

BATCH_SIZE = 50
QUOTA_WAIT_SECONDS = 60
MAX_RETRIES = 4


class CachedEmbeddings(Embeddings):
    """Keeps vectors on disk and waits when the per-minute quota runs out.

    The Gemini free tier allows 100 embeddings per minute, fewer than the evaluation
    documents need. Delete the cache if the wrapped class starts to change its input.
    """

    def __init__(self, inner: Embeddings, path: Path) -> None:
        self._inner = inner
        self._path = path
        self._vectors: dict[str, list[float]] = (
            json.loads(path.read_text("utf-8")) if path.exists() else {}
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if f"doc:{t}" not in self._vectors]
        for start in range(0, len(missing), BATCH_SIZE):
            batch = missing[start : start + BATCH_SIZE]
            vectors = self._wait_for_quota(
                lambda b=batch: self._inner.embed_documents(b)
            )
            for text, vector in zip(batch, vectors, strict=True):
                self._vectors[f"doc:{text}"] = vector
            self._save()
        return [self._vectors[f"doc:{text}"] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        key = f"query:{text}"
        if key not in self._vectors:
            self._vectors[key] = self._wait_for_quota(
                lambda: self._inner.embed_query(text)
            )
            self._save()
        return self._vectors[key]

    def _save(self) -> None:
        self._path.parent.mkdir(exist_ok=True)
        self._path.write_text(json.dumps(self._vectors), "utf-8")

    @staticmethod
    def _wait_for_quota(call: Callable[[], T]) -> T:
        for _ in range(MAX_RETRIES):
            try:
                return call()
            except Exception as e:
                if "RESOURCE_EXHAUSTED" not in str(e):
                    raise
            logger.info("Quota reached, waiting %d seconds", QUOTA_WAIT_SECONDS)
            time.sleep(QUOTA_WAIT_SECONDS)
        return call()
