from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from app.rag.store import DocumentStore, StoredDocument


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


# Cosine to the query [1, 0]: same 1, near 0.8, unrelated 0.
DIRECTIONS = {"same": [2.0, 0.0], "near": [0.8, 0.6], "unrelated": [0.0, 1.0]}


class DirectionEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [DIRECTIONS[text] for text in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def test_search_drops_chunks_below_the_minimum_similarity(tmp_path):
    store = DocumentStore(DirectionEmbeddings(), tmp_path, "directions")
    chunks = [Document(t, metadata={"page": 1}) for t in DIRECTIONS]
    store.add("id-1", "a.pdf", chunks)

    def found(min_similarity):
        chunks = store.search("query", k=3, min_similarity=min_similarity)
        return [chunk.page_content for chunk in chunks]

    assert found(-1) == ["same", "near", "unrelated"]
    assert found(0.7) == ["same", "near"]
    assert found(0.9) == ["same"]


def test_index_searches_deeper_than_the_chroma_default(store):
    # The misses depend on how the index was built, so small fake data cannot
    # reproduce them reliably. This protects the setting that prevents them.
    index = store._chroma._collection.configuration["hnsw"]

    assert index["space"] == "cosine"
    assert index["ef_search"] == 500


def test_delete_removes_only_the_chosen_document(store):
    store.add("id-1", "b.pdf", [Document("Same text", metadata={"page": 1})])
    store.add(
        "id-2",
        "A.pdf",
        [Document(text, metadata={"page": 1}) for text in ("Same text", "More")],
    )
    assert store.list_documents() == [
        StoredDocument("id-2", "A.pdf", 2),
        StoredDocument("id-1", "b.pdf", 1),
    ]

    assert store.delete("id-2") is True

    assert store.list_documents() == [StoredDocument("id-1", "b.pdf", 1)]
    [chunk] = store.search("Same text", k=10)
    assert chunk.metadata["document_id"] == "id-1"
    assert store.delete("id-2") is False
