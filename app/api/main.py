from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import Settings, settings
from app.llm.client import LLMClient
from app.logging import configure_logging, log_progress
from app.observability.langfuse import LangfuseObserver
from app.retrieval.index import HybridRetriever
from app.schemas import FeedbackRequest, RecommendationRequest, ScoringWeights
from app.services.feedback_store import FeedbackStore
from app.services.preference_extractor import PreferenceExtractor
from app.services.recommender import RecommendationService
from app.services.scorer_config import load_scoring_weights
from app.services.session_memory import SessionStore, build_session_store
from app.services.user_profiles import UserProfileStore


logger = logging.getLogger(__name__)


def create_app(app_settings: Settings = settings) -> FastAPI:
    configure_logging(app_settings.log_level, app_settings.log_file_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        retriever = HybridRetriever(
            docs_path=app_settings.retrieval_docs_path,
            embedding_model_name=app_settings.embedding_model_name,
            index_dir=app_settings.index_dir,
            dense_weight=app_settings.dense_retrieval_weight,
            sparse_weight=app_settings.sparse_retrieval_weight,
        )
        scoring_weights = load_scoring_weights(
            str(app_settings.scorer_config_path),
            ScoringWeights(
                current_intent_weight=app_settings.current_intent_weight,
                retrieval_relevance_weight=app_settings.retrieval_relevance_weight,
                history_personalization_weight=app_settings.history_personalization_weight,
                negative_tag_penalty=app_settings.negative_tag_penalty,
            ),
        )
        app.state.recommendation_service = RecommendationService(
            retriever=retriever,
            preference_extractor=PreferenceExtractor(),
            user_profile_store=UserProfileStore(users_path=str(app_settings.users_path)),
            llm_client=LLMClient(api_key=app_settings.openai_api_key, model=app_settings.openai_model),
            observer=LangfuseObserver(enabled=app_settings.langfuse_enabled),
            default_top_k=app_settings.top_k,
            rerank_k=app_settings.rerank_k,
            scoring_weights=scoring_weights,
        )
        app.state.session_store = build_session_store(
            backend=app_settings.session_backend,
            redis_url=app_settings.redis_url,
            max_turns=app_settings.session_max_turns,
            default_session_id=app_settings.default_session_id,
        )
        app.state.feedback_store = FeedbackStore(str(app_settings.feedback_path))
        logger.info("Application startup complete")
        yield
        app.state.recommendation_service.observer.flush()

    app = FastAPI(title=app_settings.app_name, lifespan=lifespan)

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        start = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request_failed",
                extra={
                    "path": request.url.path,
                    "method": request.method,
                },
            )
            raise
        duration_ms = round((perf_counter() - start) * 1000, 2)
        logger.info(
            "request_completed",
            extra={
                "path": request.url.path,
                "method": request.method,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_, exc: Exception):
        logger.exception("Unhandled application error", exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/recommend")
    async def recommend(request: RecommendationRequest, x_session_id: str | None = Header(default=None)):
        service: RecommendationService = app.state.recommendation_service
        session_store: SessionStore = app.state.session_store
        log_progress(logger, "recommendation_request_received", 10, mode=request.mode, user_id=request.user_id)
        effective_request, session_id = _attach_session_history(request, x_session_id, session_store)
        log_progress(
            logger,
            "recommendation_context_ready",
            35,
            mode=request.mode,
            user_id=request.user_id,
            session_id=session_id,
            history_length=len(effective_request.history or []),
        )
        result = await service.recommend(effective_request)
        if session_id:
            session_store.append_turn(session_id=session_id, user_message=request.message, assistant_message=result.answer)
        log_progress(
            logger,
            "recommendation_completed",
            100,
            mode=request.mode,
            session_id=session_id,
            candidate_count=len(result.candidates),
        )
        headers = {"X-Session-Id": session_id} if session_id else None
        return JSONResponse(content=result.model_dump(), headers=headers)

    @app.post("/recommend/stream")
    async def recommend_stream(request: RecommendationRequest, x_session_id: str | None = Header(default=None)):
        service: RecommendationService = app.state.recommendation_service
        session_store: SessionStore = app.state.session_store
        log_progress(logger, "stream_request_received", 10, mode=request.mode, user_id=request.user_id)
        effective_request, session_id = _attach_session_history(request, x_session_id, session_store)
        log_progress(logger, "stream_context_ready", 35, mode=request.mode, session_id=session_id, history_length=len(effective_request.history or []))

        async def event_stream():
            collected: list[str] = []
            async for chunk in service.stream_recommendation(effective_request):
                collected.append(chunk)
                yield chunk
            if session_id:
                session_store.append_turn(session_id=session_id, user_message=request.message, assistant_message="".join(collected))
            log_progress(logger, "stream_completed", 100, mode=request.mode, session_id=session_id, chunks=len(collected))

        headers = {"X-Session-Id": session_id} if session_id else None
        return StreamingResponse(event_stream(), media_type="text/plain", headers=headers)

    @app.post("/feedback")
    async def feedback(request: FeedbackRequest):
        feedback_store: FeedbackStore = app.state.feedback_store
        log_progress(logger, "feedback_request_received", 20, mode=request.mode, rating=request.rating)
        feedback_store.append(request)
        log_progress(
            logger,
            "feedback_stored",
            100,
            mode=request.mode,
            user_id=request.user_id,
            session_id=request.session_id,
            rating=request.rating,
            selected_title=request.selected_title,
        )
        return {"status": "stored"}

    return app


def _attach_session_history(
    request: RecommendationRequest,
    x_session_id: str | None,
    session_store: SessionStore,
) -> tuple[RecommendationRequest, str | None]:
    if request.user_id:
        return request, None

    session_id = session_store.get_or_create_session_id(x_session_id)
    if request.reset_session:
        session_store.clear(session_id)
        history = request.history or []
    elif request.history is None:
        history = session_store.get_history(session_id)
    else:
        history = request.history

    return RecommendationRequest(
        message=request.message,
        history=history,
        user_id=request.user_id,
        top_k=request.top_k,
        reset_session=request.reset_session,
        mode=request.mode,
    ), session_id


app = create_app()
