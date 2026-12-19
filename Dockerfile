# Multi-stage slim CPU-only Dockerfile for PawLift (<350 MB image, <400 MB peak RAM)
FROM python:3.11-slim AS builder

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-prod.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-prod.txt \
    && find /opt/venv -type d -name "__pycache__" -exec rm -rf {} + \
    && find /opt/venv -type d -name "tests" -exec rm -rf {} +


FROM python:3.11-slim AS runtime

# libgomp1 is required by LightGBM & OpenMP on Debian slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash pawlift

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

COPY backend ./backend
COPY frontend ./frontend
COPY ml/__init__.py ml/preprocessing.py ml/counterfactual.py ./ml/
COPY scripts/__init__.py scripts/init_db.py scripts/seed_db.py scripts/check_parity.py ./scripts/
COPY LICENSE ./LICENSE

USER pawlift
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=12s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=10)" || exit 1

CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
