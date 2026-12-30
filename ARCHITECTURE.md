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
| 4. Improve RAG | Threshold, citations, refusal, query rewriting, more reliable index; prefixes measured and rejected | Done; before and after in `eval/README.md` |
| 5. Present | List and delete documents, web page, README | Done |

## Structure

```
app/
├── main.py           app, logging, error mapping
├── config.py         settings, read from the environment and .env
├── dependencies.py   creates and connects objects; chooses the models
├── ollama_models.py  lists the chat models installed in Ollama
├── provider_models.py lists the models a Gemini or Anthropic key gives access to
├── schemas.py        requests and responses
├── errors.py         InvalidDocumentError (422), ProviderError (503)
├── api/              documents, chat
├── static/           web page: HTML, CSS and JavaScript, no build step
└── rag/
    ├── pdf.py        bytes to pages
    ├── chunking.py   pages to chunks (1000 characters, 200 overlap)
    ├── store.py      DocumentStore (Chroma)
    ├── files.py      FileStore: the original PDFs
    ├── passages.py   finds the sentence that supports an answer
    ├── pages.py      draws a page with that sentence highlighted
    ├── prompts.py
    ├── ingestion.py  IngestionService
    └── answering.py  RAGService
```

**Upload** (`POST /api/documents`)

1. Validate type, size and signature, compute the SHA-256.
2. Return the existing document if it is already stored.
3. Extract pages; reject the file if there is no text.
4. Split each page and store chunks with `document_id`, `filename`, `page` and
   `chunk_index`. Keep the original file, to show its pages later.

**List and delete** (`GET /api/documents`, `DELETE /api/documents/{document_id}`)

The list is built from the metadata of the chunks. Deleting removes every chunk of the
document and the original file. Neither calls a model.

**Cited page** (`POST /api/documents/{document_id}/pages/{number}`)

Returns the page as a PNG with the given passage highlighted. It is a POST because the
passage is document text, and URLs are written to the server log.

**Question** (`POST /api/chat`)

1. With history, the LLM rewrites the question so it stands alone, using the last 4
   messages. An empty result falls back to the original question.
2. Retrieve the 3 nearest chunks, optionally from one document, and drop those below
   `MIN_SIMILARITY`. If none is left, return `found: false` without another LLM call.
3. Number the pages and send them with the question to the LLM, which must cite them
   like [1] or reply `NOT_FOUND`.
4. Remove citations of pages that do not exist. Return the answer, `found` and only the
   cited pages, each with the sentence that shares most words with the answer.

## Decisions

**Keep LangChain, with the RAG flow in plain Python.** It already provides interfaces
for chat models and embeddings, so we write none of our own. Cost: a large dependency.

**Gemini or Ollama, chosen by `PROVIDER`.** Gemini needs no local resources; Ollama has
no quota and keeps documents on the machine. Only two functions in `dependencies.py`
differ. Cost: results and thresholds do not carry over from one to the other.

**Each request may choose the provider and model that write the answer.** Search always
uses `PROVIDER`, so the documents stay indexed once. The web page remembers the choice in
the browser. Ollama lists its installed chat models; Gemini and Anthropic list the models
of their key. Cost: with either of them chosen, the question and the excerpts leave the
machine.

**Anthropic only answers.** It has no embedding models, so it cannot be `PROVIDER`.
Models that support it may pass a declined request to another model (`fallbacks`), and a
refusal that remains is reported as such, not as missing information.

**Typed keys stay in memory.** A key typed in the page is checked by listing its models,
then kept until the server stops: it is not written to disk or the browser, and no response
contains it. It takes the place of the one in `.env`. Cost: it is typed again after a
restart, and, with no login, whoever reaches the server can use it.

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
results; the LLM judges the rest. Similarities of relevant and irrelevant chunks overlap,
so a strict threshold would drop good answers. This reduces hallucinations, it does not
remove them.

**History only rewrites the question.** Keeps the answer prompt small and less exposed
to injection. Cost: one more LLM call, and requests about a previous answer do not work.
The prompt includes two examples: without them, `llama3.1:8b` also rewrote questions that
were already clear, and could answer the previous question instead of the new one.
Measured gain on follow-up questions: evidence hit@3 from 0.86 to 1.00.

**Deeper index search (`ef_search` 500).** Chroma's search is approximate. With the
default value, 17 of 25 rebuilt indexes missed at least one of the best chunks; with 500,
none did. Cost: slower searches, not noticeable at this scale.

**No embedding prefixes, 1000-character chunks, 3 chunks per question.** Prefixes and
chunks of 500, 700 and 1500 characters gave the same evidence hit@3 on `tune` (0.79).

**Pages drawn on the server with PDFium (`pypdfium2`).** The page only shows an image, so
it needs no PDF library in the browser. The passage is located by comparing letters and
digits, because pypdf and PDFium place spaces differently: every sentence of the three
evaluation PDFs was found. Cost: one more dependency, a copy of each PDF on disk, and text
that cannot be selected.

**The highlighted sentence is chosen by shared words, not by the LLM.** It needs no extra
call and the sentence always exists in the document. Cost: it is a guess. It contained the
annotated evidence in 16 of 17 cases on `tune` and `follow_up`, and in 4 of 6 on `test`.

**Plain HTML and JavaScript.** The page only has to show answers and sources. No build
step, no CORS.

## Known limitations

- Scanned PDFs are not supported.
- Listing documents reads the metadata of every chunk; fine at this scale.
- The Gemini free tier allows 100 embeddings per minute, one per chunk. Uploading a
  document with more than 100 chunks fails with 503.
- Ollama fails when one request carries too much text: 264 chunks worked, 508 chunks of
  1000 characters did not. Uploading such a document returns 503.
- The Gemini threshold (0.55) is a cautious estimate from six questions, and stage 4 was
  measured only with Ollama.
- The Gemini free tier uses submitted content to improve Google products. Use public
  documents only.
- A citation shows which page the model used, not that the statement is correct. The model
  sometimes cites nothing; the web page then says so.
- Documents uploaded before the app kept the original files show no page until they are
  uploaded again.
- Index settings apply when a collection is created. After changing them, delete
  `chroma_data/` and upload again.
- `gemini-embedding-2` ignores the `task_type` that LangChain sends: vectors were
  identical with and without it (checked 2026-12-30). No workaround is needed.
