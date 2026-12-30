import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.dependencies import (
    build_rag_service,
    get_ingestion_service,
    get_settings,
)
from app.errors import InvalidDocumentError, ProviderError

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Build the services now, so a bad configuration stops the app at startup.
    get_ingestion_service()
    settings = get_settings()
    build_rag_service(settings.provider, settings.llm_model)
    yield


app = FastAPI(title="AI Document Analyzer API", version="1.0.0", lifespan=lifespan)
app.include_router(documents_router, prefix="/api")
app.include_router(chat_router, prefix="/api")


@app.exception_handler(InvalidDocumentError)
def handle_invalid_document(
    request: Request, error: InvalidDocumentError
) -> JSONResponse:
    return JSONResponse(
        {"detail": str(error)}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT
    )


@app.exception_handler(ProviderError)
def handle_provider_error(request: Request, error: ProviderError) -> JSONResponse:
    logger.error("Provider failure", exc_info=error)
    return JSONResponse(
        {"detail": str(error)}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE
    )


@app.get("/api/health")
def check_health() -> dict[str, str]:
    return {"status": "ok"}


# Last, because it matches every path the routes above do not.
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
