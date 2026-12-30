import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.errors import ProviderError


@dataclass(frozen=True)
class StoredDocument:
    document_id: str
    filename: str
    chunk_count: int


class DocumentStore:
    """Stores and searches document chunks. The only class that knows Chroma."""

    def __init__(
        self, embeddings: Embeddings, directory: Path, embedding_model: str
    ) -> None:
        # One collection per model: vectors from different models are not comparable.
        # Chroma rejects some characters that model names use, such as ":".
        model_name = re.sub(r"[^A-Za-z0-9.-]+", "-", embedding_model)
        self._chroma = Chroma(
            collection_name=f"documents-{model_name}",
            embedding_function=embeddings,
            persist_directory=str(directory),
            # Chroma's search is approximate. With the default ef_search (100) it
            # sometimes missed the best chunk, even with only a few hundred.
            collection_configuration={"hnsw": {"space": "cosine", "ef_search": 500}},
        )

    def find(self, document_id: str) -> StoredDocument | None:
        try:
            found = self._chroma.get(
                where={"document_id": document_id}, include=["metadatas"]
            )
        except Exception as e:
            raise ProviderError("The document store could not be read.") from e
        metadatas = found["metadatas"]
        if not metadatas:
            return None
        return StoredDocument(document_id, metadatas[0]["filename"], len(metadatas))

    def list_documents(self) -> list[StoredDocument]:
        """Return the stored documents, sorted by filename."""
        try:
            metadatas = self._chroma.get(include=["metadatas"])["metadatas"]
        except Exception as e:
            raise ProviderError("The document store could not be read.") from e
        chunk_counts = Counter(
            (metadata["document_id"], metadata["filename"]) for metadata in metadatas
        )
        documents = [StoredDocument(*key, n) for key, n in chunk_counts.items()]
        return sorted(documents, key=lambda document: document.filename.lower())

    def delete(self, document_id: str) -> bool:
        """Delete a document. Return False if it was not stored."""
        if self.find(document_id) is None:
            return False
        try:
            self._chroma.delete(where={"document_id": document_id})
        except Exception as e:
            raise ProviderError("The document could not be deleted.") from e
        return True

    def add(
        self, document_id: str, filename: str, chunks: list[Document]
    ) -> StoredDocument:
        try:
            self._chroma.add_texts(
                texts=[chunk.page_content for chunk in chunks],
                metadatas=[
                    {
                        **chunk.metadata,
                        "document_id": document_id,
                        "filename": filename,
                        "chunk_index": index,
                    }
                    for index, chunk in enumerate(chunks)
                ],
                ids=[f"{document_id}:{index}" for index in range(len(chunks))],
            )
        except Exception as e:
            raise ProviderError("The document could not be indexed.") from e
        return StoredDocument(document_id, filename, len(chunks))

    def search(
        self,
        question: str,
        k: int,
        document_id: str | None = None,
        min_similarity: float = -1.0,
    ) -> list[Document]:
        """Return up to k chunks, nearest first, with at least the given similarity.

        Similarity is the cosine, from -1 to 1. Chroma returns 1 minus that value.
        """
        where = {"document_id": document_id} if document_id else None
        try:
            found = self._chroma.similarity_search_with_score(
                question, k=k, filter=where
            )
        except Exception as e:
            raise ProviderError("The documents could not be searched.") from e
        return [chunk for chunk, distance in found if 1 - distance >= min_similarity]
