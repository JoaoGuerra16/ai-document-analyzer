from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import BaseMessage
from pydantic import Field

from app.rag.files import FileStore
from app.rag.store import DocumentStore


class RecordingChatModel(FakeListChatModel):
    """Fake LLM that keeps the prompts it receives."""

    prompts: list[str] = Field(default_factory=list)

    def _call(self, messages: list[BaseMessage], *args, **kwargs) -> str:
        self.prompts.append("\n".join(message.text for message in messages))
        return super()._call(messages, *args, **kwargs)


def make_pdf(*page_texts: str) -> bytes:
    """Build a minimal PDF with one line of text per page."""
    font_id = 3
    page_ids = [4 + 2 * i for i in range(len(page_texts))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects = [
        "<</Type/Catalog/Pages 2 0 R>>",
        f"<</Type/Pages/Kids[{kids}]/Count {len(page_ids)}>>",
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    for page_id, text in zip(page_ids, page_texts, strict=True):
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET"
        objects.append(
            f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents {page_id + 1} 0 R"
            f"/Resources<</Font<</F1 {font_id} 0 R>>>>>>"
        )
        objects.append(f"<</Length {len(stream)}>>stream\n{stream}\nendstream")

    pdf = "%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    pdf += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    pdf += f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\n"
    pdf += f"startxref\n{xref}\n%%EOF"
    return pdf.encode("ascii")


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys of the developer's shell must not reach the tests."""
    for name in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def store(tmp_path: Path) -> DocumentStore:
    return DocumentStore(DeterministicFakeEmbedding(size=32), tmp_path, "fake-model")


@pytest.fixture
def llm() -> RecordingChatModel:
    return RecordingChatModel(responses=["The deadline is 30 days [1]."])


@pytest.fixture
def files(tmp_path: Path) -> FileStore:
    return FileStore(tmp_path / "files")
