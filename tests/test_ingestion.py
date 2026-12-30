import pytest
from conftest import make_pdf

from app.errors import InvalidDocumentError
from app.rag.chunking import split_pages
from app.rag.ingestion import IngestionService
from app.rag.pdf import Page, extract_pages


@pytest.fixture
def service(store, files):
    return IngestionService(store, files, chunk_size=1000, chunk_overlap=200)


def test_page_numbers_skip_pages_without_text():
    pages = extract_pages(make_pdf("First page", "", "Third page"))

    assert pages == [Page(1, "First page"), Page(3, "Third page")]


@pytest.mark.parametrize("content", [make_pdf(""), b"%PDF-1.4 broken"])
def test_unusable_pdf_is_rejected(content):
    with pytest.raises(InvalidDocumentError):
        extract_pages(content)


def test_chunks_never_mix_pages():
    pages = [Page(1, "alpha " * 30), Page(2, "beta " * 30)]

    chunks = split_pages(pages, chunk_size=50, chunk_overlap=10)

    assert {chunk.metadata["page"] for chunk in chunks} == {1, 2}
    for chunk in chunks:
        word = "alpha" if chunk.metadata["page"] == 1 else "beta"
        assert set(chunk.page_content.split()) == {word}


def test_same_file_is_indexed_once(service, store):
    content = make_pdf("Notice period", "Payment terms")

    first = service.ingest(content, "contract.pdf")
    second = service.ingest(content, "copy.pdf")

    assert not first.already_indexed
    assert second.already_indexed
    assert second.document == first.document
    assert len(store.search("anything", k=10)) == 2


def test_different_files_with_the_same_name_stay_separate(service):
    first = service.ingest(make_pdf("Version one"), "contract.pdf")
    second = service.ingest(make_pdf("Version two"), "contract.pdf")

    assert first.document.document_id != second.document.document_id


def test_original_file_is_kept_repaired_and_deleted(service, files):
    content = make_pdf("Notice period")
    document_id = service.ingest(content, "contract.pdf").document.document_id
    assert files.read(document_id) == content

    # A document indexed before the app kept the files.
    files.delete(document_id)
    assert service.ingest(content, "contract.pdf").already_indexed
    assert files.read(document_id) == content

    assert service.delete(document_id) is True
    assert files.read(document_id) is None
    assert service.delete(document_id) is False


def test_file_store_rejects_paths(files):
    with pytest.raises(ValueError):
        files.read("../secret")
