import pytest
from conftest import make_pdf
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import Settings
from app.dependencies import get_ingestion_service, get_rag_service, get_settings
from app.main import app
from app.rag.answering import RAGService
from app.rag.ingestion import IngestionService
from app.rag.store import DocumentStore

MAX_UPLOAD_BYTES = 2000


class BrokenEmbeddings(DeterministicFakeEmbedding):
    def embed_documents(self, texts):
        raise ConnectionError("internal provider detail")


def use_store(store, llm):
    app.dependency_overrides = {
        get_settings: lambda: Settings(
            _env_file=None, gemini_api_key="test", max_upload_bytes=MAX_UPLOAD_BYTES
        ),
        get_ingestion_service: lambda: IngestionService(store, 1000, 200),
        get_rag_service: lambda: RAGService(llm, store, k=3, min_similarity=-1),
    }


@pytest.fixture
def client(store, llm):
    use_store(store, llm)
    # Without "with", the startup code that needs a real key does not run.
    yield TestClient(app)
    app.dependency_overrides = {}


def upload(client, content, content_type="application/pdf"):
    return client.post(
        "/api/documents", files={"file": ("contract.pdf", content, content_type)}
    )


def test_upload_then_ask(client):
    uploaded = upload(client, make_pdf("Cover", "The deadline is 30 days"))
    assert uploaded.status_code == 200
    document = uploaded.json()
    assert document["filename"] == "contract.pdf"
    assert document["chunk_count"] == 2
    assert document["already_indexed"] is False

    response = client.post(
        "/api/chat",
        json={
            "question": "The deadline is 30 days",
            "document_id": document["document_id"],
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "The deadline is 30 days [1].",
        "found": True,
        "sources": [
            {
                "number": 1,
                "document_id": document["document_id"],
                "filename": "contract.pdf",
                "page": 2,
            }
        ],
    }


@pytest.mark.parametrize(
    ("content", "content_type", "expected_status"),
    [
        (b"text", "text/plain", 400),
        (b"not a pdf", "application/pdf", 400),
        (b"%PDF" + b"0" * MAX_UPLOAD_BYTES, "application/pdf", 413),
        (b"%PDF-1.4 broken", "application/pdf", 422),
        (make_pdf(""), "application/pdf", 422),
    ],
)
def test_invalid_upload_status(client, content, content_type, expected_status):
    assert upload(client, content, content_type).status_code == expected_status


def test_blank_question_is_rejected(client):
    assert client.post("/api/chat", json={"question": "  "}).status_code == 422


def test_provider_failure_returns_503_without_details(client, llm, tmp_path):
    broken = DocumentStore(BrokenEmbeddings(size=32), tmp_path / "broken", "fake-model")
    use_store(broken, llm)

    response = upload(client, make_pdf("Text"))

    assert response.status_code == 503
    assert "internal provider detail" not in response.text
