# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

FROM ghcr.io/astral-sh/uv:0.9-python3.12-trixie-slim AS builder
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
ENV UV_PYTHON=/usr/local/bin/python3.12
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

FROM base
# Only the app dependencies should show up in the SBOM.
RUN pip uninstall -y --root-user-action=ignore pip && useradd --uid 10001 --no-create-home app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /srv
COPY app ./app
COPY model ./model

# Last, so that images of different versions share every layer.
ARG VERSION=dev
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    WEB_CONCURRENCY=4 \
    APP_VERSION=$VERSION
USER 10001
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/v2/health/ready', timeout=2)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
