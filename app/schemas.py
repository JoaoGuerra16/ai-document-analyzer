from typing import Annotated, Literal

from pydantic import BaseModel, Field, SecretStr, StringConstraints

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ProviderName = Literal["gemini", "ollama", "anthropic"]


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int


class UploadResponse(DocumentResponse):
    already_indexed: bool


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: NonEmptyText
    document_id: str | None = None
    history: list[Message] = []
    # Who writes the answer. The configured provider when not set.
    provider: ProviderName | None = None
    model: str | None = Field(default=None, pattern=r"^[\w.:/-]{1,100}$")


class ProviderResponse(BaseModel):
    name: ProviderName
    model: str
    available: bool
    # The configured provider, which also does the search.
    default: bool
    # The models that can be picked from a list. Others can be typed.
    models: list[str]


class KeyRequest(BaseModel):
    # Length is checked in the route: a validation error would repeat the key.
    key: SecretStr


class SourceResponse(BaseModel):
    number: int
    document_id: str
    filename: str
    page: int
    passage: str


class PageRequest(BaseModel):
    passage: str = Field(default="", max_length=5000)


class ChatResponse(BaseModel):
    answer: str
    found: bool
    sources: list[SourceResponse]
