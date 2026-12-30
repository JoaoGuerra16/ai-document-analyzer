from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    already_indexed: bool


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: NonEmptyText
    document_id: str | None = None
    history: list[Message] = []


class SourceResponse(BaseModel):
    number: int
    document_id: str
    filename: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    found: bool
    sources: list[SourceResponse]
