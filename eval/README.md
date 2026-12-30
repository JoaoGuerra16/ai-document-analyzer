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
- **Questions:** 38, each with a reference answer. Answerable questions list the pages
  that contain the answer and a phrase that proves it. A test checks every phrase.

| Split | Answerable | Not in the documents | Use |
|---|---|---|---|
| `tune` | 14 | 4 | Choose settings such as the threshold |
| `test` | 8 | 4 | Report results; never used to choose settings |
| `follow_up` | 7 | 1 | Develop and judge query rewriting; not an independent test |

## Metrics

- **hit@k:** share of questions with a relevant chunk in the first k results.
- **MRR@10:** average of 1 / position of the first relevant chunk.
- **page:** a chunk counts if it comes from an annotated page.
- **evidence:** the chunk must also contain the annotated phrase.

- **answered / refused:** answerable questions that got an answer, and the others that
  were refused.
- **cited_relevant_page:** answers that cite at least one annotated page.

Answers are reviewed by hand against the reference.

## Results

Measured on 2026-12-30 with Ollama (`llama3.1:8b`, `embeddinggemma`): chunks of 1000
characters with 200 overlap, 3 chunks per question. "Before" is the code without the
stage 4 changes, but with the more reliable index, so that only the changes differ.

| | Before | After |
|---|---|---|
| `tune` evidence hit@3 | 0.79 | 0.79 |
| `test` evidence hit@3 | 0.75 | 0.75 |
| `follow_up` evidence hit@3 | 0.86 | 1.00 |
| `follow_up` evidence MRR@10 | 0.79 | 0.93 |
| Shown sources that are annotated pages | 28 of 70 | 23 of 28 |
| Sources shown for questions without an answer | 24 | 0 |

Manual review of the answers:

| | Before | After |
|---|---|---|
| `tune`, answerable (14) | 11 correct, 1 partial, 1 unsupported, 1 refused | 11 correct, 1 partial, 2 refused |
| `test`, answerable (8) | 6 correct, 1 partial, 1 refused | 5 correct, 1 partial, 2 refused |
| `follow_up` (7) | 5 correct, 1 unsupported, 1 wrong | 5 correct, 1 partial, 1 refused |
| Not in the documents (9) | 9 refused | 9 refused |

What this shows:

- Wrong and unsupported answers went from 3 to 0. The price is more refusals, including
  two where the answer was retrieved (`test-2`, `follow-5`).
- Sources became useful: most cited pages are the annotated ones.
- Rewriting helps retrieval, but can lose detail: in `follow-1` it dropped the name of
  the service model, and the answer mixed two models.
- Three `follow_up` questions change the subject. They were added after the web page
  showed that the first rewrite prompt could replace a new question with the previous one.
  On 19 clear questions after unrelated conversations, the final prompt left 18
  unchanged; the version without examples left 5.
- The threshold only stops questions far from the documents, such as `tune-18`.
- `test-3` still fails because the right chunk is not among the first three.

With so few questions, one answer changes a result by 7 to 20 points. Treat the numbers
as indications, and compare runs only within the same provider.

`baseline-gemini.json` is older: 25 questions, default index and no stage 4 changes. It is
not comparable with the table above.
