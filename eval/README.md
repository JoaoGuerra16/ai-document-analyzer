# Evaluation

Measures how well the system finds and uses the right text.

```bash
PROVIDER=ollama python -m eval.run_eval --name my-change
```

The script indexes the documents from scratch, searches and answers every question, and
writes `results/<name>.json`. It calls the real models of the chosen provider. With the
Gemini free tier it waits when the limit of 100 embeddings per minute is reached.
Vectors are cached in `.cache/`, so later runs are faster.

## Data

- **Documents:** three NIST publications, chosen because their topics overlap and make
  retrieval harder. Works of the US government, free to use with attribution:
  [SP 800-145](https://doi.org/10.6028/NIST.SP.800-145),
  [CSWP 29](https://doi.org/10.6028/NIST.CSWP.29) and
  [AI 100-1](https://doi.org/10.6028/NIST.AI.100-1).
- **Questions:** 25, each with a reference answer. Answerable questions list the pages
  that contain the answer and a phrase that proves it. A test checks every phrase.

| Split | Answerable | Not in the documents | Use |
|---|---|---|---|
| `tune` | 6 | 2 | Choose settings such as the threshold |
| `test` | 8 | 4 | Report results; never used to choose settings |
| `follow_up` | 5 | 0 | Decide whether query rewriting is worth it |

## Metrics

- **hit@k:** share of questions with a relevant chunk in the first k results.
- **MRR@10:** average of 1 / position of the first relevant chunk.
- **page:** a chunk counts if it comes from an annotated page.
- **evidence:** the chunk must also contain the annotated phrase.

Answers are reviewed by hand against the reference.

## Baseline

Before any RAG improvement: chunks of 1000 characters with 200 overlap, 3 chunks per
question. Measured on 2026-12-30.

| | Gemini | Ollama |
|---|---|---|
| Models | `gemini-3.5-flash-lite`, `gemini-embedding-2` | `llama3.1:8b`, `embeddinggemma` |
| `test` page hit@3 | 1.00 | 1.00 |
| `test` evidence hit@3 | 0.75 | 0.75 |
| `test` evidence MRR@10 | 0.63 | 0.63 |
| `follow_up` evidence hit@3 | 0.60 | 0.80 |

Manual review of the answers:

| | Gemini | Ollama |
|---|---|---|
| `tune`, answerable | 6 of 6 correct | 6 of 6 correct |
| `test`, answerable | 5 of 8 correct, 3 partial | 6 of 8 correct, 1 partial, 1 wrongly refused |
| `follow_up` | 2 of 5 correct, 1 wrong, 2 wrongly refused | 3 of 5 correct, 1 unsupported, 1 wrong |
| Not in the documents | 6 of 6 refused | 6 of 6 refused |

What this shows:

- The right page is always found for `test`, but sometimes through the wrong chunk.
  `test-3` and `test-5` fail for that reason with both providers.
- Follow-up questions are searched without their context, so some find nothing useful.
- Refusal already works. A threshold has to avoid making it worse.

With so few questions, one answer changes a result by 12 to 20 points. Treat the numbers
as indications, and compare runs only within the same provider.
