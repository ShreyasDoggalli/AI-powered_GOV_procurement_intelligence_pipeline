# ============================================================================
# Dockerfile — Government Procurement Intelligence Pipeline
# ============================================================================
# Build:  docker compose build
# Run:    docker compose up -d
# ============================================================================

FROM python:3.11-slim

# ── System deps for psycopg2 + ML libraries ─────────────────────────────────
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory inside the container ───────────────────────────────────
WORKDIR /app

# ── Copy requirements first (layer caching: pip install only re-runs ─────────
#    when requirements.txt changes, not when code changes)
COPY requirements.txt .

# ── Install Python dependencies (excluding airflow — too heavy) ──────────────
RUN pip install --no-cache-dir --upgrade pip && \
    grep -v "apache-airflow" requirements.txt | pip install --no-cache-dir -r /dev/stdin

# ── Copy project code ───────────────────────────────────────────────────────
COPY . .

# ── Create data and model directories ───────────────────────────────────────
RUN mkdir -p data/raw data/processed/staging data/processed/marts models logs

# ── Make shell scripts executable ────────────────────────────────────────────
RUN chmod +x scripts/*.sh 2>/dev/null || true

# ── Default command: run the full pipeline ───────────────────────────────────
CMD ["python", "main.py"]
