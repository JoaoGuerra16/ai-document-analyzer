import hashlib
import logging
from dataclasses import dataclass

from app.rag.chunking import split_pages
from app.rag.pdf import extract_pages
from app.rag.store import DocumentStore, StoredDocument

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    document: StoredDocument
    already_indexed: bool


class IngestionService:
    """Turns a PDF into stored, searchable chunks."""

    def __init__(
        self, store: DocumentStore, chunk_size: int, chunk_overlap: int
    ) -> None:
        self._store = store
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def ingest(self, content: bytes, filename: str) -> IngestionResult:
        document_id = hashlib.sha256(content).hexdigest()
        existing = self._store.find(document_id)
        if existing:
            logger.info("Document %s is already indexed", document_id[:12])
            return IngestionResult(existing, already_indexed=True)

        pages = extract_pages(content)
        chunks = split_pages(pages, self._chunk_size, self._chunk_overlap)
        document = self._store.add(document_id, filename, chunks)
        logger.info(
            "Indexed document %s: %d pages with text, %d chunks",
            document_id[:12],
            len(pages),
            len(chunks),
        )
        return IngestionResult(document, already_indexed=False)
