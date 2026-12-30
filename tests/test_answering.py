import pytest
from langchain_core.documents import Document

from app.rag.answering import NO_RESULTS_ANSWER, RAGService, Source, Turn


@pytest.fixture
def service(llm, store):
    return RAGService(llm, store, k=3)


def test_empty_store_does_not_call_the_llm(service, llm):
    answer = service.answer("What is the deadline?")

    assert answer.text == NO_RESULTS_ANSWER
    assert answer.sources == []
    assert llm.prompts == []


def test_answer_uses_the_retrieved_context_and_reports_pages(service, llm, store):
    store.add(
        "id-1",
        "contract.pdf",
        [
            Document("Deadline: 30 days", metadata={"page": 4}),
            Document("Counted from signature", metadata={"page": 4}),
        ],
    )

    answer = service.answer("What is the deadline?")

    assert answer.text == "The deadline is 30 days."
    assert answer.sources == [Source("id-1", "contract.pdf", 4)]
    [prompt] = llm.prompts
    assert "Deadline: 30 days" in prompt
    assert "What is the deadline?" in prompt


def test_only_the_last_four_messages_reach_the_prompt(service, llm, store):
    store.add("id-1", "a.pdf", [Document("Text", metadata={"page": 1})])
    history = [Turn("user", f"message-{number}") for number in range(5)]

    service.answer("Question", history=history)

    [prompt] = llm.prompts
    assert "message-0" not in prompt
    assert "message-1" in prompt
    assert "message-4" in prompt
