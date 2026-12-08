"""FastAPI application entrypoint."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from app.agent.types import ChatTurn
from app.llm.groq_client import USER_KEY_RE, InvalidApiKeyError
from app.logging_setup import configure_logging
from app.schemas.request import ChatRequest, ChatResponse
from app.services import agent_service

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Startup / shutdown hooks.

    Warm-up builds the pipeline before the first request, so configuration
    problems show up in the startup log.
    """
    logger.info("AI Agent API starting up")
    await asyncio.to_thread(agent_service.warm_up)
    yield
    logger.info("AI Agent API shutting down")


app = FastAPI(
    title="AI Agent API",
    description="LLM-driven tool-calling agent with deep research and answer checking.",
    version="0.7.0",
    lifespan=lifespan,
)

# ── CORS — allow frontend (Vercel) to call backend (HF Spaces) ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: lock down to your Vercel domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please try again later."},
    )


# Visitors may use their own Groq key: sent per request in this header, used
# only for that request, never stored or logged by the server.
USER_KEY_HEADER = "X-Groq-Api-Key"


def _user_key(raw: str | None) -> str | None:
    """Validate the optional own-key header (shape only; Groq checks the rest)."""
    if raw is None or not raw.strip():
        return None
    key = raw.strip()
    if not USER_KEY_RE.match(key):
        raise HTTPException(
            status_code=400,
            detail="That doesn't look like a Groq API key (they start with 'gsk_').",
        )
    return key


def _chat_kwargs(request: ChatRequest, user_key: str | None) -> dict[str, Any]:
    return {
        "query": request.query,
        "history": [ChatTurn(role=m.role, content=m.content) for m in request.history],
        "profile_context": request.profile_context,
        "session_context": request.session_context,
        "user_api_key": user_key,
    }


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.get("/quota")
def quota(x_groq_api_key: str | None = Header(default=None, alias=USER_KEY_HEADER)) -> dict[str, Any]:
    """Free-tier quota for the meter: the visitor's own key if sent, else the shared keys.

    With a key, this also validates it (one tiny request on that key).
    """
    user_key = _user_key(x_groq_api_key)
    try:
        return agent_service.quota_status(user_key)
    except InvalidApiKeyError:
        raise HTTPException(status_code=401, detail="Groq rejected this API key.") from None
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None


@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    x_groq_api_key: str | None = Header(default=None, alias=USER_KEY_HEADER),
) -> ChatResponse:
    """Answer a query and return the full result in one response.

    Deliberately a plain ``def``: the pipeline is blocking (sync HTTP
    calls, sleeps for rate limiting), so FastAPI runs it in its
    threadpool instead of on the event loop.
    """
    try:
        result, memory_extraction = agent_service.chat(
            **_chat_kwargs(request, _user_key(x_groq_api_key)),
        )
    except RuntimeError as exc:
        logger.error("Agent error: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ChatResponse.from_result(result, memory_extraction)


@app.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    x_groq_api_key: str | None = Header(default=None, alias=USER_KEY_HEADER),
) -> StreamingResponse:
    """Same as /chat, streamed as Server-Sent Events.

    Progress events (status, tool_call, tool_result, plan, aspect, critic)
    arrive as they happen; the last event is ``result`` with the full
    ChatResponse, or ``error``.
    """
    user_key = _user_key(x_groq_api_key)
    return StreamingResponse(
        agent_service.stream_chat(**_chat_kwargs(request, user_key)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
