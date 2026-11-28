# Serving image: FastAPI + trained artifacts.
# Train first (python -m fraud.train) so ./artifacts exists, then:
#   docker build -t fraud-api .
#   docker run -p 8000:8000 fraud-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    ARTIFACTS_DIR=/app/artifacts \
    PREDICTION_LOG=/app/logs/predictions.jsonl \
    MPLCONFIGDIR=/tmp/matplotlib

# libgomp1 is required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/ src/
COPY configs/ configs/
COPY artifacts/model.joblib artifacts/feature_store.joblib artifacts/

RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "fraud.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
