# =============================================================================
# Cloud-Agnostic Multi-Stage OCI Dockerfile (Managed deterministically by `uv`)
# Runs identically on Docker, Compose, Kubernetes, Nomad, ECS, or Bare-Metal
# =============================================================================
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY loans_credit_policies/ ./loans_credit_policies/

RUN uv sync --frozen --no-dev --no-editable

# =============================================================================
# Runtime Stage — Minimal, Non-Root, Immutable & Pre-Warmed Singleton
# =============================================================================
FROM python:3.12-slim-bookworm AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY configs/ ./configs/
COPY contracts/ ./contracts/
COPY models/ ./models/
COPY reports/manifests/ ./reports/manifests/

RUN mkdir -p /app/reports/telemetry && chown -R appuser:appuser /app

USER appuser
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080

EXPOSE 8080

CMD ["sh", "-c", "uvicorn loans_credit_policies.serving.app:get_asgi_app --factory --host 0.0.0.0 --port ${PORT:-8080} --workers 2"]
