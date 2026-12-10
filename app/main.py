"""FastAPI application entrypoint for Veltrix PeopleOps Assistant."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.database import get_connection, get_employee
from app.exceptions import (
    BadRequestError,
    ServiceNotReadyError,
    SessionOwnershipError,
    UnauthorizedEmployeeError,
)
from app.ingestion.pipeline import run_ingestion
from app.llm.client import LLMClient
from app.logging_config import configure_logging
from app.orchestrator import ChatOrchestrator
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.retriever import PolicyRetriever
from app.schemas import ChatRequest, ChatResponse, HealthResponse
from app.sessions import SessionStore
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def build_orchestrator(
    settings: Settings,
    *,
    embedder: EmbeddingProvider | None = None,
    llm_client: LLMClient | None = None,
) -> ChatOrchestrator:
    """Run ingestion and assemble ChatOrchestrator with all dependencies."""
    store, _ = run_ingestion(settings, embedder=embedder)
    retriever = PolicyRetriever(store, max_corpus_tokens=settings.max_corpus_tokens)
    client = llm_client or LLMClient(settings)
    tool_registry = ToolRegistry(settings.db_path)
    session_store = SessionStore(settings.db_path)
    return ChatOrchestrator(
        settings=settings,
        retriever=retriever,
        llm_client=client,
        tool_registry=tool_registry,
        session_store=session_store,
    )


def create_app(
    settings: Settings | None = None,
    *,
    embedder: EmbeddingProvider | None = None,
    llm_client: LLMClient | None = None,
    sync_startup: bool = False,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ready = False
        app.state.ingestion_error = None
        app.state.orchestrator = None

        def _init() -> None:
            try:
                orch = build_orchestrator(cfg, embedder=embedder, llm_client=llm_client)
                app.state.orchestrator = orch
                app.state.ready = True
                logger.info("service_ready")
            except Exception as exc:
                app.state.ingestion_error = type(exc).__name__
                logger.exception("startup_ingestion_failed")

        if sync_startup:
            _init()
            yield
        else:
            task = asyncio.create_task(asyncio.to_thread(_init))
            app.state.startup_task = task
            yield
            if not task.done():
                task.cancel()

    app = FastAPI(title="Veltrix PeopleOps Assistant", version="1.0.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.ready = False
    app.state.ingestion_error = None
    app.state.orchestrator = None

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Section 9.1 requires HTTP 400 (instead of FastAPI's default 422) for missing/invalid body.
        return JSONResponse(status_code=400, content={"detail": "Invalid request body"})

    @app.exception_handler(BadRequestError)
    async def bad_request_handler(request: Request, exc: BadRequestError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(UnauthorizedEmployeeError)
    async def unauthorized_handler(
        request: Request, exc: UnauthorizedEmployeeError
    ) -> JSONResponse:
        return JSONResponse(status_code=401, content={"detail": str(exc)})

    @app.exception_handler(SessionOwnershipError)
    async def forbidden_handler(request: Request, exc: SessionOwnershipError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @app.exception_handler(ServiceNotReadyError)
    async def not_ready_handler(request: Request, exc: ServiceNotReadyError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/health", response_model=HealthResponse)
    async def health() -> Any:
        if not app.state.ready or app.state.orchestrator is None:
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(
        payload: ChatRequest,
        x_employee_id: str | None = Header(default=None, alias="X-Employee-Id"),
    ) -> ChatResponse:
        if not app.state.ready or app.state.orchestrator is None:
            raise ServiceNotReadyError("Service ingestion has not completed yet.")

        if not x_employee_id or not x_employee_id.strip():
            raise UnauthorizedEmployeeError("Missing X-Employee-Id header.")

        with get_connection(cfg.db_path, readonly=True) as conn:
            requester = get_employee(conn, x_employee_id.strip())

        if requester is None:
            raise UnauthorizedEmployeeError("Unknown employee ID.")

        orchestrator: ChatOrchestrator = app.state.orchestrator
        return await asyncio.to_thread(
            orchestrator.handle_chat,
            session_id=payload.session_id,
            message=payload.message,
            requester=requester,
        )

    return app


app = create_app()
