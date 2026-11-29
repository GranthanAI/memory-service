# --- Build stage ---
FROM python:3.12-slim AS builder

WORKDIR /build

# Compilers and libev headers in case a dependency (cassandra-driver) has no wheel for the platform
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libev-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Dependencies into a virtualenv that is copied to the runtime stage
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir -r requirements.txt

# --- Runtime stage ---
FROM python:3.12-slim AS runner

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libev4 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

COPY app/ ./app/

USER app

# 8000 = HTTP (/health, /internal/*, /memory/*, /metrics); 50051 = this service's own gRPC (memory context)
EXPOSE 8000 50051

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# One process runs the API AND every background worker/consumer (they start in the FastAPI lifespan, app/core/container.py), so
# there is a single command. WEB_CONCURRENCY must stay 1: each uvicorn worker would start its own gRPC server on 50051 and its own
# in-process workers. Scale by running more containers (the Kafka consumer groups split the work).
# FORWARDED_ALLOW_IPS: comma-separated proxy IPs/CIDRs whose X-Forwarded-* headers are trusted (the gateway / LB).
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY:-1} --proxy-headers --forwarded-allow-ips ${FORWARDED_ALLOW_IPS:-127.0.0.1}"]
