# Backend: autoresearch graph served by `langgraph dev` (LangGraph API server).
# The frontend talks to this over HTTP via the LangGraph SDK (RemoteGraph).
# Candidate code is NOT executed here — it is delegated to the sandbox service.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

# libgomp1 is needed by some scientific wheels pulled in transitively.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the package (pyproject is the source of truth) + the langgraph dev server.
COPY pyproject.toml README.md ./
COPY autoresearch ./autoresearch
COPY schemas ./schemas
COPY baseline_agent ./baseline_agent
COPY scripts ./scripts
COPY configs ./configs
COPY langgraph.json ./

RUN pip install . "langgraph-cli[inmem]>=0.1.55"

EXPOSE 2024

# In-memory dev server; persistence is per-process (see README note).
CMD ["langgraph", "dev", "--host", "0.0.0.0", "--port", "2024", "--no-browser"]
