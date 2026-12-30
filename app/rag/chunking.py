from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.pdf import Page


def split_pages(
    pages: list[Page], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Split each page on its own, so every chunk belongs to exactly one page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.create_documents(
        texts=[page.text for page in pages],
        metadatas=[{"page": page.number} for page in pages],
    )
