# Architecture

How the system works and why. Working rules are in `CLAUDE.md`.

## Scope

Upload text-based PDFs, ask questions about them, get answers with citations. One
local user, a handful of documents.

Out of scope: authentication, agents, microservices, Docker, streaming, OCR,
reranking and hybrid search.

## Status

| Stage | Content | State |
|---|---|---|
| 1. Run | Merged history, dependencies, model, HTTP errors | Done; checked by hand against the real Gemini API |
| 2. Structure | Settings, components, page metadata, hash IDs, tests | Done |
| 3. Measure | Evaluation set, script and baseline; Ollama as a second provider | Done; results in `eval/README.md` |
| 4. Improve RAG | Threshold, citations, refusal; prefixes and query rewriting if they measure better | Planned |
| 5. Present | List and delete documents, web page, README | Planned |

Update this table and move content from "Target" to "Current" as each stage lands.

## Current

```
app/
├── main.py           app, logging, error mapping
├── config.py         settings, read from the environment and .env
├── dependencies.py   creates and connects objects; chooses Gemini or Ollama
├── schemas.py        requests and responses
├── errors.py         InvalidDocumentError (422), ProviderError (503)
├── api/              documents, chat
└── rag/
    ├── pdf.py        bytes to pages
    ├── chunking.py   pages to chunks (1000 characters, 200 overlap)
    ├── store.py      DocumentStore (Chroma)
    ├── prompts.py
    ├── ingestion.py  IngestionService
    └── answering.py  RAGService
```

**Upload** (`POST /api/documents`)

1. Validate type, size and signature, compute the SHA-256.
2. Return the existing document if it is already stored.
3. Extract pages; reject the file if there is no text.
4. Split each page and store chunks with `document_id`, `filename`, `page` and
   `chunk_index`.

**Question** (`POST /api/chat`)

1. Retrieve the 3 nearest chunks, optionally from one document.
2. If the store has no match, return a fixed answer without calling the LLM.
3. Send the chunks, the last 4 history messages and the question to the LLM.
4. Return the answer and the file and page of every retrieved chunk.

## Target

What stages 4 and 5 change:

- `answering.py`: relevance threshold, `not_found` status, numbered citations. Only
  cited sources are returned; citations that do not exist are dropped.
- Query rewriting: with history, turn the question into one that stands alone. If that
  fails, use the original. History then leaves the answer prompt.
- `embeddings.py`: Gemini embeddings with task prefixes, if they measure better.
- `store.py` and `api/documents.py`: list and delete documents.
- `static/`: web page.

## Decisions

Accepted for the target; implemented only where "Status" says so.

**Keep LangChain, with the RAG flow in plain Python.** It already provides interfaces
for chat models and embeddings, so we write none of our own. Cost: a large dependency.

**Gemini or Ollama, chosen by `PROVIDER`.** Gemini needs no local resources; Ollama has
no quota and keeps documents on the machine. Only two functions in `dependencies.py`
differ. Cost: results and thresholds do not carry over from one to the other.

**One `DocumentStore` for Chroma.** Upload and search share the same collection
settings, and the rest of the code does not depend on Chroma. Cost: replacing Chroma
means rewriting this class.

**Split by page.** Gives exact page citations. Cost: sentences that cross a page break
are cut.

**SHA-256 of the file as document ID.** Avoids duplicates and clashes between equal
file names. Cost: changing the chunking requires deleting `chroma_data/` and uploading
again.

**Collection name includes the embedding model.** Vectors from different models are
never mixed.

**Loose threshold plus refusal by the LLM.** The threshold removes clearly irrelevant
results; the LLM judges the rest. This reduces hallucinations, it does not remove them.

**History only rewrites the question.** Keeps the answer prompt small and less exposed
to injection. Cost: requests about a previous answer do not work. The feature stays
only if it improves retrieval on follow-up questions.

**Plain HTML and JavaScript.** The page only has to show answers and sources. No build
step, no CORS.

## Known limitations

- Scanned PDFs are not supported.
- Listing documents reads the metadata of every chunk; fine at this scale.
- The Gemini free tier allows 100 embeddings per minute, one per chunk. Uploading a
  document with more than 100 chunks fails with 503. Ollama has no such limit.
- The Gemini free tier uses submitted content to improve Google products. Use public
  documents only.
- `sources` lists every retrieved page, including pages the answer did not use.
- `gemini-embedding-2` ignores the `task_type` that LangChain sends: vectors were
  identical with and without it (checked 2026-12-30). No workaround is needed.
