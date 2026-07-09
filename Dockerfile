FROM python:3.11-slim

WORKDIR /app

# System deps for pdfplumber (uses pillow/pdfminer) kept minimal
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

RUN useradd -m appuser && mkdir -p /app/data && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health', timeout=3)" || exit 1

# --workers 1: SQLite (both the LangGraph checkpoint DB and the accounts
# DB) doesn't handle concurrent writers across separate processes safely.
# Single-worker + async FastAPI handles meaningful concurrent load fine for
# this app's request pattern. For true multi-process/multi-replica scaling,
# swap SqliteSaver -> PostgresSaver and DATABASE_URL -> Postgres first (see
# README "Production notes") — only then raise --workers or replica count.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
