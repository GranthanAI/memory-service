"""
app/main.py

FastAPI Application Entry Point.

Route map:
  GET  /health                    — Liveness probe (shallow — no infra checks)
  GET  /internal/health/ready     — Readiness probe (deep — all infra checks)
  POST /internal/memory/context   — Memory context retrieval (LLM Service)
  GET  /metrics                   — Prometheus metrics endpoint
"""

import uuid

from fastapi import FastAPI, Request
from prometheus_client import make_asgi_app

from app.api.routers import api_router
from app.core.config import settings
from app.core.logging import clear_log_context, set_log_context, setup_logging
from app.core.sentry import init_sentry_from_settings
from app.lifespan import lifespan

setup_logging(
    debug_mode=False
)  # INFO to stdout (JSON): without it the root logger stays at WARNING and every INFO line is lost
# The API and every worker/consumer (outbox, memory-update, summary, fact, embedding, retry
# scheduler, billing events, deletes) run in
# this one process, so this single call covers all of them.
init_sentry_from_settings(settings)

app = FastAPI(
    title="GraphGPT Memory Service",
    description=(
        "Derived Cognitive AI Memory Engine. "
        "Converts raw conversational data into structured, queryable memory "
        "representations that power personalized AI responses."
    ),
    version="4.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ── HTTP Tracing Middleware ───────────────────────────────────────────────────
@app.middleware("http")
async def trace_id_middleware(request: Request, call_next):
    trace_id = request.headers.get("X-Trace-ID") or request.headers.get("X-Request-ID")
    if not trace_id:
        trace_id = str(uuid.uuid4())

    set_log_context(trace_id=trace_id)
    try:
        response = await call_next(request)
        response.headers["X-Trace-ID"] = trace_id
        return response
    finally:
        clear_log_context()


# ── Internal API routes ───────────────────────────────────────────────────────
app.include_router(api_router)

# ── Public, user-facing routes (/memory/*, JWT-authenticated, via the gateway) ──
from app.api.user_memory import router as user_memory_router  # noqa: E402

app.include_router(user_memory_router)

# ── Prometheus metrics sub-app ────────────────────────────────────────────────
# Mounted as a separate ASGI sub-app at /metrics.
# Compatible with standard Prometheus scrape configs.
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


# ── Liveness probe ────────────────────────────────────────────────────────────
@app.get(
    "/health",
    summary="Liveness Probe",
    description=(
        "Shallow liveness probe — confirms the process is alive and the event loop is "
        "responding. Does NOT check infrastructure health. Use GET /internal/health/ready "
        "for full deep readiness verification."
    ),
    tags=["Observability"],
)
def health_check():
    """Process-level liveness check. Always returns 200 if the server is running."""
    return {"status": "healthy"}
