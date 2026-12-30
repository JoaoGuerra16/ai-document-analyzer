from typing import Annotated

from fastapi import APIRouter, Depends

from app.dependencies import get_rag_service
from app.rag.answering import RAGService, Turn
from app.schemas import ChatRequest, ChatResponse, SourceResponse

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("")
def ask_question(
    request: ChatRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> ChatResponse:
    answer = service.answer(
        request.question,
        request.document_id,
        [Turn(message.role, message.content) for message in request.history],
    )
    return ChatResponse(
        answer=answer.text,
        found=answer.found,
        sources=[
            SourceResponse(
                number=source.number,
                document_id=source.document_id,
                filename=source.filename,
                page=source.page,
            )
            for source in answer.sources
        ],
    )
