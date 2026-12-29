# Detective AI — production image
# Core pipeline (incl. OpenCV video ingestion) + RAG embeddings.
# Add the "cv" extra only to upgrade detection from MobileNet-SSD to YOLOv8.
FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --prefix=/install ".[embeddings]"

FROM python:3.12-slim

# OpenCV needs glib even in its headless build.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /usr/sbin/nologin detective
WORKDIR /app

COPY --from=builder /install /usr/local
COPY src ./src
COPY benchmarks ./benchmarks
COPY frontend ./frontend

RUN mkdir -p /app/data/videos && chown -R detective:detective /app/data

# The app runs from the source tree in /app/src: it finds its prompts, the
# detector model and the frontend next to the code, and writes only under
# DATA_DIR (the SQLite fallback database and the kept footage). Mount a
# volume there to keep uploaded footage across restarts.
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    DATA_DIR=/app/data \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000

USER detective
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/api/health').raise_for_status()"

CMD ["uvicorn", "detective_ai.api.app:app", "--host", "0.0.0.0", "--port", "8000"]