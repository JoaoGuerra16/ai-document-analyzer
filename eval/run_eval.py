"""Measure retrieval and collect answers for manual review.

Calls the real models of the configured provider. Run from the repository root:

    PROVIDER=ollama python -m eval.run_eval --name my-change
"""

import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

from langchain_core.documents import Document

from app.dependencies import create_embeddings, create_llm, get_settings
from app.rag.answering import RAGService, Turn
from app.rag.files import FileStore
from app.rag.ingestion import IngestionService
from app.rag.store import DocumentStore
from eval.cached_embeddings import CachedEmbeddings

logger = logging.getLogger("eval.run_eval")

EVAL_DIR = Path(__file__).parent
SEARCH_DEPTH = 10


def first_rank(
    chunks: list[Document], relevant: list[dict], *, exact: bool
) -> int | None:
    """Return the 1-based position of the first relevant chunk.

    A chunk is relevant when it comes from an annotated page. With exact=True it must
    also contain the annotated evidence, which shows when chunking hides the answer.
    """
    for rank, chunk in enumerate(chunks, start=1):
        text = " ".join(chunk.page_content.split())
        for item in relevant:
            same_page = (chunk.metadata["filename"], chunk.metadata["page"]) == (
                item["document"],
                item["page"],
            )
            if same_page and (not exact or item["evidence"] in text):
                return rank
    return None


def summarise(ranks: list[int | None]) -> dict[str, float]:
    """Aggregate the ranks of questions that have an answer in the documents."""
    count = len(ranks)
    return {
        **{
            f"hit@{k}": round(sum(r is not None and r <= k for r in ranks) / count, 3)
            for k in (1, 3, 5)
        },
        f"mrr@{SEARCH_DEPTH}": round(sum(1 / r for r in ranks if r) / count, 3),
    }


def summarise_splits(results: list[dict]) -> dict[str, dict]:
    metrics = {}
    for split in ("tune", "test", "follow_up"):
        in_split = [r for r in results if r["split"] == split]
        answerable = [r for r in in_split if r["answerable"]]
        unanswerable = [r for r in in_split if not r["answerable"]]
        metrics[split] = {
            "questions": len(answerable),
            "page": summarise([r["page_rank"] for r in answerable]),
            "evidence": summarise([r["evidence_rank"] for r in answerable]),
            "answered": sum(r["found"] for r in answerable),
            "cited_relevant_page": sum(r["cites_relevant_page"] for r in answerable),
            "unanswerable": len(unanswerable),
            "refused": sum(not r["found"] for r in unanswerable),
        }
    return metrics


def evaluate(question: dict, store: DocumentStore, service: RAGService) -> dict:
    relevant = question["relevant"]
    history = [Turn(**message) for message in question.get("history", [])]
    started = time.perf_counter()
    answer = service.answer(question["question"], history=history)
    seconds = round(time.perf_counter() - started, 1)
    # Search deeper than the service does, to see how far away the evidence was.
    chunks = store.search(answer.search_question, k=SEARCH_DEPTH)
    sources = [(source.filename, source.page) for source in answer.sources]
    return {
        "id": question["id"],
        "split": question["split"],
        "question": question["question"],
        "search_question": answer.search_question,
        "answerable": bool(relevant),
        "page_rank": first_rank(chunks, relevant, exact=False),
        "evidence_rank": first_rank(chunks, relevant, exact=True),
        "retrieved": [
            f"{chunk.metadata['filename']}#{chunk.metadata['page']}" for chunk in chunks
        ],
        "reference": question["reference"],
        "answer": answer.text,
        "found": answer.found,
        "sources": [f"{filename}#{page}" for filename, page in sources],
        "cites_relevant_page": any(
            (item["document"], item["page"]) in sources for item in relevant
        ),
        "seconds": seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="name of the results file")
    name = parser.parse_args().name

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("eval").setLevel(logging.INFO)

    settings = get_settings()
    embeddings = CachedEmbeddings(
        create_embeddings(settings),
        EVAL_DIR / ".cache" / f"{settings.embedding_model}.json",
    )
    questions = json.loads((EVAL_DIR / "questions.json").read_text("utf-8"))

    # Index from scratch, so results never depend on the local database.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        store = DocumentStore(embeddings, Path(directory), settings.embedding_model)
        files = FileStore(Path(directory) / "files")
        ingestion = IngestionService(
            store, files, settings.chunk_size, settings.chunk_overlap
        )
        chunk_counts = {
            path.name: ingestion.ingest(
                path.read_bytes(), path.name
            ).document.chunk_count
            for path in sorted((EVAL_DIR / "documents").glob("*.pdf"))
        }
        service = RAGService(
            create_llm(settings), store, settings.retrieval_k, settings.min_similarity
        )
        results = []
        for question in questions:
            results.append(evaluate(question, store, service))
            logger.info("Answered %s", question["id"])

    metrics = summarise_splits(results)
    report = {
        "settings": settings.model_dump(
            mode="json",
            exclude={"gemini_api_key", "chroma_dir", "files_dir", "max_upload_bytes"},
        ),
        "chunks": chunk_counts,
        "metrics": metrics,
        "results": results,
    }
    output = EVAL_DIR / "results" / f"{name}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
