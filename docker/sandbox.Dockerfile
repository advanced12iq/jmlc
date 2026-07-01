# Sandbox: isolated executor for LLM-generated candidate code.
# Slim image (no langchain / langgraph / secrets). Reuses the project's
# SubprocessEvaluator via PYTHONPATH (source copied, package NOT pip-installed,
# so heavy backend deps are never pulled).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

# libgomp1 is required by lightgbm / catboost / xgboost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY docker/requirements-sandbox.txt ./
RUN pip install -r requirements-sandbox.txt

# Only the evaluator + schemas + sandbox app — no LLM / graph code.
COPY autoresearch ./autoresearch
COPY schemas ./schemas
COPY sandbox ./sandbox

# Run as a non-root user with no shell privileges.
RUN useradd --create-home --uid 10001 sandboxer
USER sandboxer

EXPOSE 8001

CMD ["uvicorn", "sandbox.app:app", "--host", "0.0.0.0", "--port", "8001"]
