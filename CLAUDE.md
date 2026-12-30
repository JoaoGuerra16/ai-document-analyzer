# AI Document Analyzer

Small portfolio RAG project: ask questions about PDFs, get cited answers.
Goal: simple, tested, easy to explain. Not a platform.
Read `ARCHITECTURE.md` before changing structure or the RAG flow.

## Workflow

1. Read the existing code and list the affected files.
2. Explain the approach briefly before editing.
3. Implement only what was asked.
4. Run the relevant tests.
5. Summarise changes, test results and open problems.

Ask first when a task needs a new dependency, a structural change or a wider scope.
Report unrelated problems; do not fix them.

## Code

- Prefer the simplest code that works. No speculative options or features.
- Add an abstraction only to remove real duplication or enable a test.
- Use functions for stateless logic, classes when there are dependencies or state.
- Type hints on public functions. Docstrings only when the name is not enough.
- Comments explain why, not what.
- Naming: `snake_case`, `PascalCase` classes, `UPPER_CASE` constants.

## Boundaries

These describe the target structure. Until stage 2 is done the code does not follow
them all; apply them to new code and do not restructure outside that task.

- `app/api/` handles HTTP only.
- `app/rag/` never imports FastAPI.
- Only `store.py` imports Chroma.
- Pass dependencies through constructors; create them in `dependencies.py`.

## Errors and logging

- Raise errors from `errors.py`; map them to HTTP in `main.py`.
- Catch only what you can handle. Chain with `raise ... from e`.
- Use `logger`, never `print`. Never log keys, document text or questions.

## Tests

- `pytest` must pass without network or a real key.
- Use fake models and a temporary Chroma directory.
- Every bug fix gets a regression test.
- `eval/` calls the real API: ask before running it.

## Dependencies and secrets

- Pin direct dependencies only. Development tools go in `requirements-dev.txt`.
- Settings live in `config.py`; new ones also go in `.env.example`.
- Never read, print or commit `.env`.

## Git

Never create branches, commit, push, merge or rebase without explicit permission.
Permission covers only the operation named.

- `main` is the only permanent branch.
- Branches: `feat/`, `fix/`, `refactor/`, `docs/`, `test/` + short kebab-case name.
- Commits: `type: imperative summary` in English, one topic each, tests passing.
- Before asking to commit, show the files and the proposed message.
- Sync: rebase on `main` if the branch is unpublished, otherwise merge `main` into it.
- Integrate through a pull request with squash merge.

## Commands

Run from the repository root with the virtual environment active.

- Create environment: `python3.13 -m venv .venv && source .venv/bin/activate`
- Install: `pip install -r requirements-dev.txt`
- Run: `uvicorn app.main:app --reload`
- Test: `pytest`
- Lint: `ruff check . && ruff format --check .`
