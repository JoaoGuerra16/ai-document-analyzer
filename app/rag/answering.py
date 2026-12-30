import logging
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from app.errors import ProviderError
from app.rag.prompts import ANSWER_PROMPT
from app.rag.store import DocumentStore

logger = logging.getLogger(__name__)

NO_RESULTS_ANSWER = "No relevant information found in the documents."
MAX_HISTORY_MESSAGES = 4


@dataclass(frozen=True)
class Turn:
    role: str
    content: str


@dataclass(frozen=True)
class Source:
    document_id: str
    filename: str
    page: int


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Source]


class RAGService:
    """Answers questions using only the stored documents."""

    def __init__(self, llm: BaseChatModel, store: DocumentStore, k: int) -> None:
        self._llm = llm
        self._store = store
        self._k = k

    def answer(
        self,
        question: str,
        document_id: str | None = None,
        history: list[Turn] | None = None,
    ) -> Answer:
        chunks = self._store.search(question, self._k, document_id)
        logger.info("Retrieved %d chunks", len(chunks))
        if not chunks:
            return Answer(NO_RESULTS_ANSWER, [])

        recent = (history or [])[-MAX_HISTORY_MESSAGES:]
        messages = ANSWER_PROMPT.format_messages(
            question=question,
            context="\n\n".join(chunk.page_content for chunk in chunks),
            history="\n".join(f"{turn.role}: {turn.content}" for turn in recent)
            or "No previous conversation.",
        )
        try:
            text = self._llm.invoke(messages).text
        except Exception as e:
            raise ProviderError("The answer could not be generated.") from e

        sources = [
            Source(
                chunk.metadata["document_id"],
                chunk.metadata["filename"],
                chunk.metadata["page"],
            )
            for chunk in chunks
        ]
        # Several chunks can come from the same page; keep the retrieval order.
        return Answer(text, list(dict.fromkeys(sources)))
