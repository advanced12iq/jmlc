# Frontend: Streamlit UI. No backend / ML dependencies — drives the backend
# over HTTP via the LangGraph SDK and renders the streamed graph state.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY docker/requirements-frontend.txt ./
RUN pip install -r requirements-frontend.txt

COPY frontend ./frontend
COPY configs ./configs

EXPOSE 8501

CMD ["streamlit", "run", "frontend/app.py", \
     "--server.address", "0.0.0.0", "--server.port", "8501", \
     "--server.headless", "true"]
