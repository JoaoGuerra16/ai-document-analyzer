from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import SecretStr

from app.config import ANSWER_MODELS, Settings
from app.dependencies import (
    answering_settings,
    get_current_settings,
    get_key_saver,
    get_local_models,
    get_model_lister,
    get_rag_builder,
)
from app.errors import ProviderError
from app.ollama_models import is_installed
from app.rag.answering import RAGService, Turn
from app.schemas import (
    ChatRequest,
    ChatResponse,
    KeyRequest,
    ProviderResponse,
    SourceResponse,
)

MAX_KEY_LENGTH = 300

router = APIRouter(prefix="/chat", tags=["chat"])


@router.get("/providers")
def list_providers(
    settings: Annotated[Settings, Depends(get_current_settings)],
    local_models: Annotated[list[str], Depends(get_local_models)],
    list_remote_models: Annotated[
        Callable[[str, SecretStr], list[str]], Depends(get_model_lister)
    ],
) -> list[ProviderResponse]:
    choices = answering_settings(settings)
    providers = []
    for name, default_model in ANSWER_MODELS.items():
        model = default_model
        models = local_models if name == "ollama" else []
        if name in choices:
            model = choices[name].llm_model
            if name != "ollama":
                key = getattr(choices[name], f"{name}_api_key")
                try:
                    models = list_remote_models(name, key)
                except ProviderError:
                    # The configured model can still be tried or another typed.
                    models = [model]
                if models and model not in models and name != settings.provider:
                    model = models[0]
        providers.append(
            ProviderResponse(
                name=name,
                model=model,
                available=name in choices,
                default=name == settings.provider,
                models=models,
            )
        )
    return providers


@router.put("/providers/{name}/key", status_code=status.HTTP_204_NO_CONTENT)
def set_api_key(
    name: Literal["gemini", "anthropic"],
    request: KeyRequest,
    save_key: Annotated[Callable[[str, SecretStr], None], Depends(get_key_saver)],
    list_remote_models: Annotated[
        Callable[[str, SecretStr], list[str]], Depends(get_model_lister)
    ],
) -> None:
    key = SecretStr(request.key.get_secret_value().strip())
    if not 0 < len(key.get_secret_value()) <= MAX_KEY_LENGTH:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Enter an API key.")
    # Listing the models is free and tells whether the key works.
    try:
        list_remote_models(name, key)
    except ProviderError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from e
    save_key(name, key)


@router.post("")
def ask_question(
    request: ChatRequest,
    build_service: Annotated[
        Callable[[str, str], RAGService], Depends(get_rag_builder)
    ],
    local_models: Annotated[list[str], Depends(get_local_models)],
    settings: Annotated[Settings, Depends(get_current_settings)],
) -> ChatResponse:
    provider = request.provider or settings.provider
    choice = answering_settings(settings).get(provider)
    if choice is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"{provider.title()} needs an API key. Add it in Settings or in .env.",
        )
    model = request.model or choice.llm_model
    # An empty list means Ollama did not answer, so let the request try.
    if provider == "ollama" and local_models and not is_installed(model, local_models):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"The model {model} is not installed. Run: ollama pull {model}",
        )
    service = build_service(provider, model)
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
                passage=source.passage,
            )
            for source in answer.sources
        ],
    )
