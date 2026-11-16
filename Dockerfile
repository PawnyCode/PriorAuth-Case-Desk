FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# 1) Dependencies first: this slow layer is cached until requirements.txt changes.
#    CPU-only torch first, so sentence-transformers doesn't pull the multi-GB GPU build.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

# 2) Bake the models into the image: no downloads at startup, no Hugging Face dependency.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1

# 3) App code last: it changes most often, and rebuilding this layer is instant.
COPY app/ app/
COPY data/corpus/ data/corpus/

# 4) Run as a normal user, with one writable folder for state (mount a volume here).
RUN useradd --create-home appuser && mkdir /data && chown appuser /data
USER appuser
ENV OPSINTEL_DB_PATH=/data/review_queue.db \
    OPSINTEL_LOG_DIR=/data/logs

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]