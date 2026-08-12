# ---------------------------------------------------------------------------
# Multi-stage build for the GenAI Dev Assistant
# ---------------------------------------------------------------------------

# ---------- Builder stage ----------
FROM python:3.11-slim AS builder

WORKDIR /app

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install into an isolated prefix that the final stage copies wholesale. This
# keeps compiler caches and build metadata out of the runtime image.
COPY requirements.txt ./
RUN pip install --prefix=/install -r requirements.txt

# ---------- Final stage ----------
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Sentence-transformers caches models here; a named volume on this path
    # avoids re-downloading the model on every container start.
    HF_HOME=/app/.cache/huggingface

COPY --from=builder /install /usr/local
COPY . .

# Run as a non-root user: the service reads files from a mounted source tree
# and has no reason to hold root.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/.cache/huggingface \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# `curl` is not present in python:*-slim, so the previous curl-based
# HEALTHCHECK reported unhealthy forever. Use the interpreter that is.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"]

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
