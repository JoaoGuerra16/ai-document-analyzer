from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status

from app.config import Settings
from app.dependencies import get_ingestion_service, get_settings
from app.rag.ingestion import IngestionService
from app.schemas import UploadResponse

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("")
def upload_document(
    file: UploadFile,
    settings: Annotated[Settings, Depends(get_settings)],
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> UploadResponse:
    if file.content_type != "application/pdf":
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "Only PDF files are supported."
        )
    # One extra byte is enough to detect a file over the limit.
    content = file.file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, "The file exceeds the size limit."
        )
    if not content.startswith(b"%PDF"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The file is not a valid PDF.")

    result = service.ingest(content, file.filename or "document.pdf")
    return UploadResponse(
        document_id=result.document.document_id,
        filename=result.document.filename,
        chunk_count=result.document.chunk_count,
        already_indexed=result.already_indexed,
    )
