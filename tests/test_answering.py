import pytest
from conftest import RecordingChatModel
from langchain_core.documents import Document
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.errors import ProviderError
from app.rag.answering import (
    NOT_FOUND_ANSWER,
    RAGService,
    Source,
    Turn,
    keep_valid_citations,
)


@pytest.fixture
def filled_store(store):
    """A store where the exact text of a chunk always finds that chunk first."""
    store.add(
        "id-1",
        "contract.pdf",
        [
            Document("Deadline: 30 days", metadata={"page": 4}),
            Document("Counted from signature", metadata={"page": 4}),
            Document("Payment terms", metadata={"page": 7}),
        ],
    )
    return store


def make_service(store, *responses, k=3, min_similarity=-1.0):
    llm = RecordingChatModel(responses=list(responses))
    return RAGService(llm, store, k, min_similarity), llm


def test_empty_store_does_not_call_the_llm(store):
    service, llm = make_service(store, "unused")

    answer = service.answer("What is the deadline?")

    assert (answer.text, answer.found, answer.sources) == (NOT_FOUND_ANSWER, False, [])
    assert llm.prompts == []


def test_unrelated_chunks_do_not_reach_the_llm(filled_store):
    service, llm = make_service(filled_store, "unused", min_similarity=0.999)

    assert service.answer("Something else").found is False
    assert llm.prompts == []


def test_only_cited_pages_are_returned_as_sources(filled_store):
    service, llm = make_service(filled_store, "It is 30 days [2].")

    answer = service.answer("Payment terms")

    # "Payment terms" is page 7 and comes first; both chunks of page 4 share number 2.
    assert answer.found is True
    assert answer.sources == [Source(2, "id-1", "contract.pdf", 4, "Deadline: 30 days")]
    [prompt] = llm.prompts
    assert "[1] contract.pdf, page 7\nPayment terms" in prompt
    assert prompt.count("contract.pdf, page 4") == 1
    assert "Deadline: 30 days" in prompt


@pytest.mark.parametrize("reply", ["NOT_FOUND.", "", "[1]", "[9]."])
def test_reply_without_an_answer_is_a_refusal(filled_store, reply):
    service, _ = make_service(filled_store, reply)

    answer = service.answer("Who signed it?")

    assert (answer.text, answer.found, answer.sources) == (NOT_FOUND_ANSWER, False, [])


@pytest.mark.parametrize(
    ("text", "expected_text", "expected_numbers"),
    [
        ("A [1][2].", "A [1][2].", {1, 2}),
        ("A [1, 2].", "A [1][2].", {1, 2}),
        ("A [1, 9]. B [0].", "A [1]. B .", {1}),
        ("No citation", "No citation", set()),
    ],
)
def test_citations_are_normalised(text, expected_text, expected_numbers):
    assert keep_valid_citations(text, 2) == (expected_text, expected_numbers)


def test_follow_up_is_rewritten_before_the_search(filled_store):
    service, llm = make_service(
        filled_store, "Payment terms", "They are fixed [1].", k=1
    )
    history = [Turn("user", f"message-{number}") for number in range(5)]

    answer = service.answer("What about them?", history=history)

    assert answer.search_question == "Payment terms"
    assert answer.sources == [Source(1, "id-1", "contract.pdf", 7, "Payment terms")]
    rewrite_prompt, answer_prompt = llm.prompts
    assert "message-0" not in rewrite_prompt
    assert "message-1" in rewrite_prompt
    assert "What about them?" in rewrite_prompt
    assert "message-4" not in answer_prompt


def test_question_without_history_is_not_rewritten(filled_store):
    service, llm = make_service(filled_store, "It is 30 days [1].")

    assert service.answer("Deadline?").search_question == "Deadline?"
    assert len(llm.prompts) == 1


def test_repeated_paragraphs_and_loose_citations_are_tidied(filled_store):
    reply = "It is 30 days. \n\nIt is 30 days. \n\n[1] \n[2]"
    service, _ = make_service(filled_store, reply)

    answer = service.answer("Payment terms")

    assert answer.text == "It is 30 days. [1][2]"
    assert [source.number for source in answer.sources] == [1, 2]


def test_refusal_is_not_reported_as_missing_information(filled_store):
    refusal = AIMessage(content="", response_metadata={"stop_reason": "refusal"})
    llm = GenericFakeChatModel(messages=iter([refusal]))
    service = RAGService(llm, filled_store, k=3, min_similarity=-1)

    with pytest.raises(ProviderError, match="declined"):
        service.answer("Payment terms")
