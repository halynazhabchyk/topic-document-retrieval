"""REST API пошуку (FastAPI)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from topic_relevance import __version__
from topic_relevance.api.schemas import (
    CollectionOut,
    DocumentOut,
    ErrorOut,
    SearchRequest,
    SearchResponseOut,
)
from topic_relevance.application.search_service import SearchService
from topic_relevance.core.config import load_config
from topic_relevance.core.errors import InvalidQueryError

_ERRORS: dict[int | str, dict[str, object]] = {422: {"model": ErrorOut}}


def create_app(service: SearchService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or SearchService.from_dataset(load_config())
        yield

    app = FastAPI(
        title="Topic relevance API",
        description="Пошук документів за тематикою користувача: TF-IDF з оцінкою достовірності",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_exception_handler(InvalidQueryError, _invalid_query)
    _register_routes(app)
    return app


async def _invalid_query(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def _service(request: Request) -> SearchService:
    service: SearchService = request.app.state.service
    return service


def _register_routes(app: FastAPI) -> None:
    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/collection", response_model=CollectionOut)
    def collection(request: Request) -> CollectionOut:
        service = _service(request)
        info = service.info
        _, max_top_k, _ = service.top_k_range
        return CollectionOut(
            title=info.title,
            documents=info.documents,
            topics=list(info.topics),
            max_top_k=max_top_k,
        )

    @app.post("/search", response_model=SearchResponseOut, responses=_ERRORS)
    def search(body: SearchRequest, request: Request) -> SearchResponseOut:
        return SearchResponseOut.from_domain(_service(request).search(body.query, body.top_k))

    @app.get(
        "/documents/{doc_id:path}", response_model=DocumentOut, responses={404: {"model": ErrorOut}}
    )
    def document(doc_id: str, request: Request) -> DocumentOut:
        try:
            text = _service(request).document_text(doc_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Документ {doc_id} не знайдено") from exc
        return DocumentOut(doc_id=doc_id, text=text)


app = create_app()
