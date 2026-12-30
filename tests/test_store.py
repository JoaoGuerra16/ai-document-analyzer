from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.rag.store import DocumentStore


def test_search_returns_the_chunk_with_its_metadata(store):
    store.add(
        "id-1",
        "contract.pdf",
        [
            Document("Notice period", metadata={"page": 1}),
            Document("Payment terms", metadata={"page": 2}),
        ],
    )

    [chunk] = store.search("Payment terms", k=1)

    assert chunk.page_content == "Payment terms"
    assert chunk.metadata == {
        "document_id": "id-1",
        "filename": "contract.pdf",
        "page": 2,
        "chunk_index": 1,
    }


def test_search_can_be_limited_to_one_document(store):
    store.add("id-1", "a.pdf", [Document("Same text", metadata={"page": 1})])
    store.add("id-2", "b.pdf", [Document("Same text", metadata={"page": 1})])

    chunks = store.search("Same text", k=10, document_id="id-2")

    assert [chunk.metadata["document_id"] for chunk in chunks] == ["id-2"]


def test_documents_survive_a_restart_but_not_a_model_change(tmp_path):
    embeddings = DeterministicFakeEmbedding(size=32)
    first = DocumentStore(embeddings, tmp_path, "model-a")
    first.add("id-1", "a.pdf", [Document("Text", metadata={"page": 1})])

    assert DocumentStore(embeddings, tmp_path, "model-a").find("id-1") is not None
    assert DocumentStore(embeddings, tmp_path, "model-b").find("id-1") is None


def test_model_names_with_a_tag_are_accepted(tmp_path):
    store = DocumentStore(DeterministicFakeEmbedding(size=32), tmp_path, "org/model:8b")

    assert store.find("missing") is None
