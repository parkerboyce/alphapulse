# AlphaPulse image — runs API or dashboard depending on the compose command.
FROM python:3.13-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps for scientific/psycopg wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for layer caching.
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --upgrade pip && pip install ".[postgres]"

# Non-root runtime user.
RUN useradd -m -u 1000 alphapulse && chown -R alphapulse:alphapulse /app
USER alphapulse

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["alphapulse", "serve", "--host", "0.0.0.0", "--port", "8000"]
