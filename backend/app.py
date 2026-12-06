"""Isolated Phase 10C FastAPI feasibility backend (not deployed to production)."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.pipeline import (
    MAX_CHARACTERS,
    MAX_DOCUMENT_WINDOWS,
    MIN_RECOMMENDED_WORDS,
    PLATT_COEF,
    PLATT_INTERCEPT,
    PRIMARY_MODEL_ID,
    PRIMARY_MODEL_REVISION,
    THR_AI_LIKE,
    THR_HUMAN_LIKE,
    InputValidationError,
    RobertaOnnxEngine,
)

# Metadata-only logger: never logs request text or document contents.
logger = logging.getLogger("lexsift.backend")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

MAX_BODY_BYTES = int(os.environ.get("LEXSIFT_MAX_BODY_BYTES", "1000000"))
MAX_CONCURRENT_REQUESTS = int(os.environ.get("LEXSIFT_MAX_CONCURRENT", "2"))
RATE_LIMIT_MAX_REQ = int(os.environ.get("LEXSIFT_RATE_LIMIT_MAX", "30"))
RATE_LIMIT_WINDOW_S = float(os.environ.get("LEXSIFT_RATE_LIMIT_WINDOW_S", "60.0"))
INFERENCE_TIMEOUT_S = float(os.environ.get("LEXSIFT_INFERENCE_TIMEOUT_S", "15.0"))

DEFAULT_ALLOWED_ORIGINS = [
    "https://lexsift.pages.dev",
    "http://127.0.0.1:4173",
    "http://localhost:5173",
]


def _parse_allowed_origins() -> list[str]:
    raw = os.environ.get("LEXSIFT_ALLOWED_ORIGINS", "")
    if not raw.strip():
        return DEFAULT_ALLOWED_ORIGINS
    return [o.strip() for o in raw.split(",") if o.strip()]


class AnalyseRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARACTERS)
    consent: bool = Field(..., description="Explicit user consent to transmit extracted text.")


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        q = self._hits[client_key]
        while q and (now - q[0]) > self.window_seconds:
            q.popleft()
        if len(q) >= self.max_requests:
            retry_after = max(1, int(math.ceil(self.window_seconds - (now - q[0]))))
            return False, retry_after
        q.append(now)
        return True, 0


import math  # noqa: E402

engine = RobertaOnnxEngine()
started_at = time.monotonic()
concurrency_sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
rate_limiter = SlidingWindowRateLimiter(RATE_LIMIT_MAX_REQ, RATE_LIMIT_WINDOW_S)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    logger.info("engine_loaded init_ms=%.2f provider=cpu", engine.init_time_ms)
    yield


app = FastAPI(
    title="Lexsift Phase 10C Backend Prototype",
    version="0.1.0-feasibility",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def enforce_body_size_and_sanitized_errors(request: Request, call_next) -> Response:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_BODY_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"error": "PAYLOAD_TOO_LARGE", "message": "Request body exceeds limit."},
                )
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"error": "INVALID_HEADER", "message": "Invalid Content-Length header."},
            )

    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        return JSONResponse(
            status_code=413,
            content={"error": "PAYLOAD_TOO_LARGE", "message": "Request body exceeds limit."},
        )

    try:
        return await call_next(request)
    except HTTPException:
        raise
    except Exception:
        return JSONResponse(
            status_code=500,
            content={"error": "INTERNAL_ERROR", "message": "An unexpected processing error occurred."},
        )


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "version": "0.1.0-feasibility",
        "uptimeSeconds": round(time.monotonic() - started_at, 2),
    }


@app.get("/ready")
async def ready() -> JSONResponse:
    if not engine.is_ready:
        return JSONResponse(
            status_code=503,
            content={"ready": False, "reason": "Model not loaded."},
        )
    return JSONResponse(
        status_code=200,
        content={
            "ready": True,
            "modelId": PRIMARY_MODEL_ID,
            "modelRevision": PRIMARY_MODEL_REVISION,
            "provider": "cpu",
            "initTimeMs": engine.init_time_ms,
        },
    )


@app.get("/capabilities")
async def capabilities() -> dict[str, object]:
    return {
        "modelId": PRIMARY_MODEL_ID,
        "modelRevision": PRIMARY_MODEL_REVISION,
        "provider": "onnxruntime-cpu",
        "maxCharacters": MAX_CHARACTERS,
        "maxBodyBytes": MAX_BODY_BYTES,
        "maxWindows": MAX_DOCUMENT_WINDOWS,
        "recommendedMinWords": MIN_RECOMMENDED_WORDS,
        "calibration": {
            "method": "platt",
            "plattCoef": PLATT_COEF,
            "plattIntercept": PLATT_INTERCEPT,
            "thrAiLike": THR_AI_LIKE,
            "thrHumanLike": THR_HUMAN_LIKE,
        },
        "limits": {
            "maxConcurrentRequests": MAX_CONCURRENT_REQUESTS,
            "rateLimitMaxRequests": RATE_LIMIT_MAX_REQ,
            "rateLimitWindowSeconds": RATE_LIMIT_WINDOW_S,
            "inferenceTimeoutSeconds": INFERENCE_TIMEOUT_S,
        },
        "privacy": {
            "explicitConsentRequired": True,
            "persistentStorage": False,
            "requestTextLogging": False,
        },
    }


@app.post("/api/v1/analyse")
async def analyse(payload: AnalyseRequest, request: Request) -> dict[str, object]:
    req_id = uuid.uuid4().hex[:12]
    if not payload.consent:
        raise HTTPException(
            status_code=400,
            detail="Explicit user consent is required before server-side analysis.",
        )

    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = rate_limiter.allow(client_ip)
    if not allowed:
        return JSONResponse(  # type: ignore[return-value]
            status_code=429,
            headers={"Retry-After": str(retry_after)},
            content={"error": "RATE_LIMITED", "message": "Too many requests. Please retry later."},
        )

    if not engine.is_ready:
        raise HTTPException(status_code=503, detail="Inference engine is not ready.")

    if concurrency_sem.locked():
        raise HTTPException(
            status_code=503,
            detail="Server is currently at concurrency capacity. Please retry shortly.",
        )

    t0 = time.perf_counter()
    async with concurrency_sem:
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(engine.analyse, payload.text),
                timeout=INFERENCE_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.warning("analyse_timeout req_id=%s", req_id)
            raise HTTPException(status_code=504, detail="Analysis timed out.") from None
        except InputValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "analyse_ok req_id=%s status=200 words=%d windows=%d latency_ms=%.2f",
        req_id,
        result["wordCount"],
        result["windowCount"],
        latency_ms,
    )
    return result
