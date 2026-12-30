import logging
import re
from dataclasses import dataclass, replace

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from app.errors import ProviderError
from app.rag.passages import find_passage
from app.rag.prompts import ANSWER_PROMPT, NOT_FOUND, REWRITE_PROMPT
from app.rag.store import DocumentStore

logger = logging.getLogger(__name__)

NOT_FOUND_ANSWER = "The documents do not contain an answer to this question."
MAX_HISTORY_MESSAGES = 4
# Matches [1] and also [1, 2], which models write despite the instructions.
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Turn:
    role: str
    content: str


@dataclass(frozen=True)
class Source:
    number: int
    document_id: str
    filename: str
    page: int
    # The sentence that most likely supports the answer.
    passage: str = ""


@dataclass(frozen=True)
class Answer:
    text: str
    found: bool
    sources: list[Source]
    # The question after adding what it needs from the conversation.
    search_question: str


class RAGService:
    """Answers questions using only the stored documents."""

    def __init__(
        self, llm: BaseChatModel, store: DocumentStore, k: int, min_similarity: float
    ) -> None:
        self._llm = llm
        self._store = store
        self._k = k
        self._min_similarity = min_similarity

    def answer(
        self,
        question: str,
        document_id: str | None = None,
        history: list[Turn] | None = None,
    ) -> Answer:
        if history:
            question = self._make_standalone(question, history)
        chunks = self._store.search(
            question, self._k, document_id, self._min_similarity
        )
        logger.info("Retrieved %d chunks", len(chunks))
        if not chunks:
            return Answer(NOT_FOUND_ANSWER, False, [], question)

        sources, excerpts = number_pages(chunks)
        text = self._ask_llm(
            ANSWER_PROMPT.format_messages(question=question, excerpts=excerpts)
        )
        # Small models sometimes reply with nothing but a citation.
        has_words = re.search(r"\w", CITATION.sub("", text))
        if not has_words or NOT_FOUND in text:
            return Answer(NOT_FOUND_ANSWER, False, [], question)
        text, cited = keep_valid_citations(tidy(text), len(sources))
        cited_sources = [
            replace(
                source,
                passage=find_passage(page_texts(chunks, source), question, text),
            )
            for source in sources
            if source.number in cited
        ]
        return Answer(text, True, cited_sources, question)

    def _make_standalone(self, question: str, history: list[Turn]) -> str:
        """Add the missing context, because search only sees the question."""
        turns = history[-MAX_HISTORY_MESSAGES:]
        rewritten = self._ask_llm(
            REWRITE_PROMPT.format_messages(
                question=question,
                history="\n".join(f"{turn.role}: {turn.content}" for turn in turns),
            )
        )
        return rewritten or question

    def _ask_llm(self, messages: list[BaseMessage]) -> str:
        try:
            reply = self._llm.invoke(messages)
        except Exception as e:
            raise ProviderError("The answer could not be generated.") from e
        # Otherwise an empty refusal would read as "not in the documents".
        if reply.response_metadata.get("stop_reason") == "refusal":
            raise ProviderError("The model declined to answer this question.")
        return reply.text.strip()


def tidy(text: str) -> str:
    """Drop repeated paragraphs and join citations left alone to the text before.

    Small models sometimes write both.
    """
    paragraphs: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if paragraphs and not re.search(r"\w", CITATION.sub("", paragraph)):
            paragraphs[-1] += " " + "".join(paragraph.split())
        elif paragraph not in paragraphs:
            paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)


def page_texts(chunks: list[Document], source: Source) -> list[str]:
    return [
        chunk.page_content
        for chunk in chunks
        if chunk.metadata["document_id"] == source.document_id
        and chunk.metadata["page"] == source.page
    ]


def number_pages(chunks: list[Document]) -> tuple[list[Source], str]:
    """Give each page one number, shared by all its chunks, in retrieval order."""
    texts: dict[tuple[str, str, int], list[str]] = {}
    for chunk in chunks:
        page = (
            chunk.metadata["document_id"],
            chunk.metadata["filename"],
            chunk.metadata["page"],
        )
        texts.setdefault(page, []).append(chunk.page_content)
    sources = [Source(number, *page) for number, page in enumerate(texts, start=1)]
    excerpts = "\n\n".join(
        f"[{source.number}] {source.filename}, page {source.page}\n"
        + "\n...\n".join(parts)
        for source, parts in zip(sources, texts.values(), strict=True)
    )
    return sources, excerpts


def keep_valid_citations(text: str, source_count: int) -> tuple[str, set[int]]:
    """Remove citations of sources that do not exist and return the cited numbers."""
    cited: set[int] = set()

    def keep_valid(match: re.Match[str]) -> str:
        numbers = [int(number) for number in match[1].split(",")]
        valid = [number for number in numbers if 1 <= number <= source_count]
        cited.update(valid)
        return "".join(f"[{number}]" for number in valid)

    return CITATION.sub(keep_valid, text).strip(), cited
