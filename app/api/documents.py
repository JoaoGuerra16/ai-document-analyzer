from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Response,
    UploadFile,
    status,
)

from app.config import Settings
from app.dependencies import (
    get_file_store,
    get_ingestion_service,
    get_settings,
    get_store,
)
from app.rag.files import FileStore
from app.rag.ingestion import IngestionService
from app.rag.pages import draw_page
from app.rag.store import DocumentStore
from app.schemas import DocumentResponse, PageRequest, UploadResponse

router = APIRouter(prefix="/documents", tags=["documents"])

# The SHA-256 of the file.
DocumentId = Annotated[str, Path(pattern="^[0-9a-f]{64}$")]


@router.get("")
def list_documents(
    store: Annotated[DocumentStore, Depends(get_store)],
) -> list[DocumentResponse]:
    return [
        DocumentResponse(
            document_id=document.document_id,
            filename=document.filename,
            chunk_count=document.chunk_count,
        )
        for document in store.list_documents()
    ]


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: DocumentId,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> None:
    if not service.delete(document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The document does not exist.")


# POST, because the passage is document text and URLs end up in the server log.
@router.post("/{document_id}/pages/{number}", response_class=Response)
def show_page(
    document_id: DocumentId,
    number: int,
    request: PageRequest,
    files: Annotated[FileStore, Depends(get_file_store)],
) -> Response:
    content = files.read(document_id)
    if content is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "The original PDF is not stored. Upload it again to see its pages.",
        )
    drawn = draw_page(content, number, request.passage)
    if drawn is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The page does not exist.")
    image, passage_found = drawn
    return Response(
        image,
        media_type="image/png",
        headers={"X-Passage-Found": str(passage_found).lower()},
    )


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
