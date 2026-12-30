import pytest
from conftest import make_pdf
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import Settings
from app.dependencies import (
    get_file_store,
    get_ingestion_service,
    get_local_models,
    get_model_lister,
    get_rag_builder,
    get_settings,
    get_store,
    get_typed_keys,
)
from app.errors import ProviderError
from app.main import app
from app.rag.answering import RAGService
from app.rag.ingestion import IngestionService
from app.rag.store import DocumentStore

MAX_UPLOAD_BYTES = 2000


def fake_list_models(provider, api_key):
    if api_key.get_secret_value().startswith("bad"):
        raise ProviderError("The models could not be listed.")
    return [f"{provider}-model-a", f"{provider}-model-b"]


class BrokenEmbeddings(DeterministicFakeEmbedding):
    def embed_documents(self, texts):
        raise ConnectionError("internal provider detail")


def use_store(store, files, llm):
    typed_keys = {}
    app.dependency_overrides = {
        get_settings: lambda: Settings(
            _env_file=None, gemini_api_key="test", max_upload_bytes=MAX_UPLOAD_BYTES
        ),
        get_store: lambda: store,
        get_file_store: lambda: files,
        get_ingestion_service: lambda: IngestionService(store, files, 1000, 200),
        get_rag_builder: lambda: (
            lambda provider, model: RAGService(llm, store, k=3, min_similarity=-1)
        ),
        get_local_models: lambda: ["llama3.1:8b", "qwen3:8b"],
        get_model_lister: lambda: fake_list_models,
        get_typed_keys: lambda: typed_keys,
    }


@pytest.fixture
def client(store, files, llm):
    use_store(store, files, llm)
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
                "passage": "The deadline is 30 days",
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


def test_provider_failure_returns_503_without_details(client, files, llm, tmp_path):
    broken = DocumentStore(BrokenEmbeddings(size=32), tmp_path / "broken", "fake-model")
    use_store(broken, files, llm)

    response = upload(client, make_pdf("Text"))

    assert response.status_code == 503
    assert "internal provider detail" not in response.text


def test_list_and_delete_documents(client):
    assert client.get("/api/documents").json() == []
    document_id = upload(client, make_pdf("One", "Two")).json()["document_id"]

    assert client.get("/api/documents").json() == [
        {"document_id": document_id, "filename": "contract.pdf", "chunk_count": 2}
    ]
    assert client.delete(f"/api/documents/{document_id}").status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{document_id}").status_code == 404


def test_web_page_and_its_files_are_served(client):
    page = client.get("/")

    assert page.status_code == 200
    for path in ("style.css", "app.js"):
        assert path in page.text
        assert client.get(f"/{path}").status_code == 200


def test_page_image(client):
    document_id = upload(client, make_pdf("Cover", "Pay in 30 days")).json()[
        "document_id"
    ]
    pages = f"/api/documents/{document_id}/pages"

    page = client.post(f"{pages}/2", json={"passage": "Pay in 30 days"})
    assert page.status_code == 200
    assert page.headers["content-type"] == "image/png"
    assert page.headers["x-passage-found"] == "true"

    other = client.post(f"{pages}/1", json={"passage": "Pay in 30 days"})
    assert other.headers["x-passage-found"] == "false"
    assert client.post(f"{pages}/3", json={}).status_code == 404
    assert client.post(f"{pages}/0", json={}).status_code == 404


def test_page_of_an_unknown_document(client):
    assert client.post(f"/api/documents/{'0' * 64}/pages/1", json={}).status_code == 404
    assert client.post("/api/documents/..%2Fx/pages/1", json={}).status_code != 200
    assert client.post("/api/documents/abc/pages/1", json={}).status_code == 422


def test_providers_and_their_models(client):
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, provider="ollama", gemini_api_key=None
    )

    providers = client.get("/api/chat/providers").json()

    by_name = {p["name"]: p for p in providers}
    assert by_name["gemini"]["available"] is False
    assert by_name["gemini"]["models"] == []
    assert by_name["ollama"]["default"] is True
    assert by_name["ollama"]["models"] == ["llama3.1:8b", "qwen3:8b"]


def test_badly_formed_model_name_is_rejected(client):
    response = client.post("/api/chat", json={"question": "Hi", "model": "no spaces!"})

    assert response.status_code == 422


def test_gemini_without_a_key_is_rejected(client):
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, provider="ollama", gemini_api_key=None
    )

    response = client.post("/api/chat", json={"question": "Hi", "provider": "gemini"})

    assert response.status_code == 400


def test_local_model_that_is_not_installed(client):
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, provider="ollama"
    )

    response = client.post("/api/chat", json={"question": "Hi", "model": "mistral"})

    assert response.status_code == 400
    assert "ollama pull mistral" in response.json()["detail"]


def test_typed_key_makes_a_provider_available_and_lists_its_models(client):
    def anthropic():
        providers = client.get("/api/chat/providers").json()
        return next(p for p in providers if p["name"] == "anthropic")

    assert anthropic()["available"] is False

    response = client.put("/api/chat/providers/anthropic/key", json={"key": " k1 "})

    assert response.status_code == 204
    listed = anthropic()
    assert listed["available"] is True
    assert listed["models"] == ["anthropic-model-a", "anthropic-model-b"]
    # The configured default is not in the list of this key.
    assert listed["model"] == "anthropic-model-a"
    assert "k1" not in client.get("/api/chat/providers").text


def test_rejected_key_is_not_kept(client):
    response = client.put(
        "/api/chat/providers/anthropic/key", json={"key": "bad-secret"}
    )

    assert response.status_code == 400
    assert "bad-secret" not in response.text
    providers = client.get("/api/chat/providers").json()
    assert not next(p for p in providers if p["name"] == "anthropic")["available"]


@pytest.mark.parametrize("key", ["", "   ", "x" * 301])
def test_empty_or_oversized_key_is_rejected(client, key):
    response = client.put("/api/chat/providers/gemini/key", json={"key": key})

    assert response.status_code == 400


def test_ollama_takes_no_key(client):
    response = client.put("/api/chat/providers/ollama/key", json={"key": "k"})

    assert response.status_code == 422
