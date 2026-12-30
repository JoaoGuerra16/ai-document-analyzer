# AI Document Analyzer

Ask questions about your PDFs and get answers that cite the page they come from. When the
documents do not contain the answer, the app says so.

A small retrieval-augmented generation (RAG) project in Python. It runs with Google Gemini
or fully on your machine with Ollama, and Anthropic's Claude can also write the answers.

## Features

- Drag and drop text-based PDFs, several at a time, and delete them when done.
- Ask about all documents or a single one, including follow-up questions.
- Answers with numbered citations. Clicking one opens the cited page, with the most
  relevant sentence highlighted.
- A clear refusal when the answer is not in the documents.
- An evaluation with annotated questions, to check that a change really helps.

## How it works

```mermaid
flowchart LR
    subgraph Upload
        A[PDF] --> B[Text per page] --> C[Chunks] --> D[(ChromaDB)]
    end
    subgraph Question
        E[Question] --> F[Rewrite if it is a follow-up] --> G[Find 3 nearest chunks]
        G --> H[LLM answers with citations] --> I[Answer and cited pages]
        G -- nothing similar --> J[Not found]
        H -- not in the chunks --> J
    end
    D --> G
```

Built with FastAPI, LangChain, ChromaDB, pypdf, PDFium and plain HTML and JavaScript. The design and
the reasons behind it are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Run it

You need Python 3.11 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then choose where the models run, in `.env`:

- **Ollama**, local and free: set `PROVIDER=ollama`, install [Ollama](https://ollama.com)
  and download the models (about 5.5 GB).

  ```bash
  ollama pull llama3.1:8b
  ollama pull embeddinggemma
  ```

- **Gemini**: keep `PROVIDER=gemini` and set `GEMINI_API_KEY` with a key from
  [Google AI Studio](https://aistudio.google.com/apikey). Google may use what you send on
  the free tier to improve its products, so use public documents only.

**Settings** in the web page chooses who writes the answers: Ollama, with the models it
detects on this computer, Gemini or Anthropic (Claude, a paid API). For the last two, paste
an API key to see the models it gives access to, or set `GEMINI_API_KEY` or
`ANTHROPIC_API_KEY` in `.env`. A typed key stays in the server's memory until it stops.
A model name can also be typed. `PROVIDER` still decides which one indexes and searches the
documents; Anthropic only writes answers.

The app has no login: whoever can reach it can use a key you typed. Keep it on your own
computer.

Start the app and open <http://localhost:8000>:

```bash
uvicorn app.main:app
```

The API documentation is at <http://localhost:8000/docs>.

| Method and path | Purpose |
|---|---|
| `POST /api/documents` | Upload a PDF |
| `GET /api/documents` | List the documents |
| `DELETE /api/documents/{document_id}` | Delete a document |
| `POST /api/documents/{document_id}/pages/{number}` | Get a page as an image, with a passage highlighted |
| `GET /api/chat/providers` | List who can write answers |
| `PUT /api/chat/providers/{name}/key` | Give a Gemini or Anthropic key, until restart |
| `POST /api/chat` | Ask a question, optionally choosing the provider and model |

## Results

Measured with Ollama on three NIST publications and 38 questions, before and after adding
citations, refusal and question rewriting:

| | Before | After |
|---|---|---|
| Right passage in the first 3 results, follow-up questions | 86% | 100% |
| Right passage in the first 3 results, test questions | 75% | 75% |
| Shown sources that are annotated pages | 28 of 70 | 23 of 28 |
| Wrong or unsupported answers | 3 | 0 |
| Correct answers, test questions | 6 of 8 | 5 of 8 |

The app now refuses more often instead of guessing. The sample is small, so the numbers are
indications. The method and the failures are in [eval/README.md](eval/README.md).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check . && ruff format --check .
```

The tests use fake models: they need no network, key or Ollama.

## Limits

- Scanned PDFs do not work, because there is no OCR.
- Files can have up to 5 MB. Very long documents can fail to index: the Gemini free tier
  allows 100 chunks per minute, and Ollama failed with about 500 chunks.
- A citation shows which page the model used, not that the statement is correct. The
  highlighted sentence is chosen by shared words and can be the wrong one.
- There is no authentication. Run it on your own machine only.
