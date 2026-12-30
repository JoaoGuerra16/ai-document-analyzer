from pathlib import Path


class FileStore:
    """Keeps the original PDFs, to show the cited pages."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def save(self, document_id: str, content: bytes) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        self._path(document_id).write_bytes(content)

    def read(self, document_id: str) -> bytes | None:
        try:
            return self._path(document_id).read_bytes()
        except FileNotFoundError:
            return None

    def delete(self, document_id: str) -> None:
        self._path(document_id).unlink(missing_ok=True)

    def _path(self, document_id: str) -> Path:
        # The ID can come from a URL: only a plain hash may become a file name.
        if not document_id.isalnum():
            raise ValueError("Invalid document ID")
        return self._directory / f"{document_id}.pdf"
