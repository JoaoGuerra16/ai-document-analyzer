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
| 2. Structure | Target components, page metadata, hash IDs, tests | Planned |
| 3. Measure | Evaluation set and script | Planned |
| 4. Improve RAG | Threshold, citations, refusal; prefixes and query rewriting if they measure better | Planned |
| 5. Present | List and delete documents, web page, README | Planned |

Update this table and move content from "Target" to "Current" as each stage lands.

## Current

| Component | Responsibility |
|---|---|
| `app/api/documents.py` | Validates the upload and runs the ingestion steps |
| `app/api/chat.py` | Receives questions and returns answers |
| `app/services/pdf_service.py` | PDF bytes to one text string |
| `app/services/text_service.py` | Text to chunks (1000 characters, 200 overlap) |
| `app/services/vector_service.py` | Embeds chunks and writes them to Chroma |
| `app/services/rag_service.py` | Retrieves chunks and generates the answer |
| `app/config.py` | Reads `GEMINI_API_KEY` |

- **Upload:** validate, extract text, split, embed, store with the file name.
- **Question:** embed the question, take the 3 nearest chunks, send them with the last
  4 history messages to Gemini, return the answer and file names.

## Target

```
app/
├── main.py           app, logging, error mapping
├── config.py         settings
├── dependencies.py   creates and connects objects
├── schemas.py        requests and responses
├── errors.py
├── api/              documents, chat
├── rag/
│   ├── pdf.py        bytes to pages
│   ├── chunking.py   pages to chunks
│   ├── embeddings.py Gemini embeddings (task prefixes under evaluation)
│   ├── store.py      DocumentStore (Chroma)
│   ├── prompts.py
│   ├── ingestion.py  IngestionService
│   └── answering.py  RAGService
└── static/           web page
```

**Upload**

1. Validate size and signature, compute the SHA-256.
2. Return the existing document if it is already stored.
3. Extract pages; reject the file if there is no text.
4. Split each page and store chunks with `document_id`, `filename`, `page` and
   `chunk_index`.

**Question**

1. With history, rewrite the question to stand alone. If that fails, use the original.
2. Retrieve the nearest chunks.
3. If none passes the threshold, return `not_found` without generating an answer.
4. Send the standalone question and numbered excerpts to the LLM.
5. If the LLM reports that the answer is missing, return `not_found`.
6. Drop citations that do not exist and return only the cited sources.

## Decisions

Accepted for the target; implemented only where "Status" says so.

**Keep LangChain, with the RAG flow in plain Python.** It already provides interfaces
for chat models and embeddings, so we write none of our own. Cost: a large dependency.

**One `DocumentStore` for Chroma.** Collection settings are duplicated today, and
changing one side breaks retrieval. Cost: replacing Chroma means rewriting this class.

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
- The Gemini free tier uses submitted content to improve Google products. Use public
  documents only.
- `sources` lists every retrieved file, including files the answer did not use.
- `gemini-embedding-2` ignores the `task_type` that LangChain sends: vectors were
  identical with and without it (checked 2026-12-30). No workaround is needed.
