import json
from functools import cache

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.rag.pdf import extract_pages
from eval import cached_embeddings
from eval.cached_embeddings import CachedEmbeddings
from eval.run_eval import EVAL_DIR, first_rank, summarise

QUESTIONS = json.loads((EVAL_DIR / "questions.json").read_text("utf-8"))
ANNOTATIONS = [
    pytest.param(item, id=f"{question['id']}-p{item['page']}")
    for question in QUESTIONS
    for item in question["relevant"]
]


@cache
def page_texts(document: str) -> dict[int, str]:
    pages = extract_pages((EVAL_DIR / "documents" / document).read_bytes())
    return {page.number: " ".join(page.text.split()) for page in pages}


@pytest.mark.parametrize("item", ANNOTATIONS)
def test_annotated_page_contains_the_evidence(item):
    assert item["evidence"] in page_texts(item["document"])[item["page"]]


def test_exact_rank_requires_the_evidence_in_the_chunk():
    chunks = [
        Document("Other text", metadata={"filename": "b.pdf", "page": 1}),
        Document("Start of page", metadata={"filename": "a.pdf", "page": 2}),
        Document("The  answer\nis here", metadata={"filename": "a.pdf", "page": 2}),
    ]
    relevant = [{"document": "a.pdf", "page": 2, "evidence": "answer is here"}]

    assert first_rank(chunks, relevant, exact=False) == 2
    assert first_rank(chunks, relevant, exact=True) == 3
    assert first_rank(chunks[:1], relevant, exact=False) is None


def test_summary_counts_missing_results_as_zero():
    assert summarise([1, 2, 4, None]) == {
        "hit@1": 0.25,
        "hit@3": 0.5,
        "hit@5": 0.75,
        "mrr@10": 0.438,
    }


class LimitedEmbeddings(DeterministicFakeEmbedding):
    """Fails once with a quota error, then works and counts the embedded texts."""

    failed: bool = False
    embedded: int = 0

    def embed_documents(self, texts):
        if not self.failed:
            self.failed = True
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        self.embedded += len(texts)
        return super().embed_documents(texts)


def test_cached_embeddings_wait_for_quota_and_reuse_vectors(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(cached_embeddings.time, "sleep", waits.append)
    inner = LimitedEmbeddings(size=8)
    path = tmp_path / "cache" / "vectors.json"

    first = CachedEmbeddings(inner, path).embed_documents(["a", "b", "a"])
    second = CachedEmbeddings(inner, path).embed_documents(["a", "b", "a"])

    assert first == second
    assert first[0] == first[2] != first[1]
    assert inner.embedded == 2
    assert waits == [cached_embeddings.QUOTA_WAIT_SECONDS]
