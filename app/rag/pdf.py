from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader

from app.errors import InvalidDocumentError


@dataclass(frozen=True)
class Page:
    number: int
    text: str


def extract_pages(content: bytes) -> list[Page]:
    """Return the pages that contain text, numbered from 1."""
    try:
        reader = PdfReader(BytesIO(content))
        texts = [page.extract_text() for page in reader.pages]
    except Exception as e:
        # Malformed files make pypdf raise many unrelated exception types.
        raise InvalidDocumentError("The PDF could not be read.") from e

    pages = [
        Page(number, text) for number, text in enumerate(texts, start=1) if text.strip()
    ]
    if not pages:
        raise InvalidDocumentError("The PDF has no extractable text.")
    return pages
