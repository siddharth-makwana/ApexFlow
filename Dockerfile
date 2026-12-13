# One image for the public demo (Hugging Face Space, port 7860) and for docker compose.
#   stage 1: build the React frontend
#   stage 2: Python runtime with CPU torch, the embedding + reranker models baked in, an embedded Redis, and gunicorn
FROM node:20-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends redis-server curl \
    && rm -rf /var/lib/apt/lists/*
# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --user -r requirements.txt

# Bake the two small models into the image so a cold start never waits on a download
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Voice models (Step 5): the Piper voice (~63 MB) and faster-whisper base.en (~145 MB). Silero VAD ships inside its wheel.
RUN python -m piper.download_voices en_US-lessac-medium --data-dir /home/user/voice_models/piper \
    && python -c "from faster_whisper import WhisperModel; WhisperModel('base.en', device='cpu', compute_type='int8')"

COPY --chown=user rag_system ./rag_system
COPY --chown=user backend/documents ./backend/documents
COPY --chown=user scripts ./scripts
COPY --chown=user deploy/start.sh ./start.sh
COPY --chown=user --from=web /web/dist ./static

# Public-demo defaults. Secrets (JWT_SECRET, SEED_USERS, GROQ_API_KEY, GEMINI_API_KEY) are NEVER baked in:
# they come from the Space's secrets or compose's environment.
ENV VOICE_MODELS_DIR=/home/user/voice_models ANONYMIZED_TELEMETRY=False PORT=7860 AUTH_REQUIRED=true PUBLIC_DEMO=true BACKEND_ENABLED=false \
    MODELS_CONFIG=rag_system/models.public.yaml STATIC_DIR=/home/user/app/static \
    EMBEDDED_REDIS=1 REDIS_URL=redis://127.0.0.1:6379/0 COOKIE_SECURE=true LOG_JSON=true \
    AUTH_DB_PATH=/home/user/app/data/auth.sqlite3 ENVIRONMENT=production
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD curl -fs http://127.0.0.1:${PORT}/livez || exit 1
CMD ["./start.sh"]
