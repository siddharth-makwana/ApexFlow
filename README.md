# RAG-LangChain-AI-System

A local, agentic RAG (Retrieval-Augmented Generation) system that answers questions from uploaded documents using hybrid retrieval and a locally-run LLM.

## What it does

- Ingests documents (PDF, DOCX, PPTX, XLSX, HTML, Markdown) and chunks them for retrieval.
- Combines semantic search (ChromaDB + sentence-transformer embeddings) with keyword search (BM25) for hybrid retrieval, then reranks results with a cross-encoder.
- Runs inference locally via Ollama, so no data leaves the machine and there's no per-call API cost.
- Includes an orchestration layer that lets the model call backend API endpoints mid-conversation to pull live data, rather than answering from static document context alone.

## Stack

- **`rag_system/`** — Python (Flask + Socket.IO) service handling ingestion, embeddings, hybrid retrieval, reranking, and the LLM/orchestration layer. Built with LangChain, ChromaDB, FAISS, and `rank-bm25`.
- **MongoDB (Atlas free tier)** — one database the Flask service talks to directly with `pymongo` (`MONGO_URI` in `.env`): sign-in accounts, chat sessions and rolling summaries, and the team/client/sector/consultation data the agentic tools read. The old Node/Express API is retired; `backend/documents/` still holds the knowledge-base text files. Chroma stays the search index, Redis the cache and rate limits.
- **`frontend/`** — React + TypeScript (Vite, MUI) chat interface.

## Running locally

Requires Python 3.10+, Node 18+, [Ollama](https://ollama.ai) running locally, and a free MongoDB Atlas cluster (`MONGO_URI` in `.env`).

```bash
# 1. RAG service
pip install -r requirements.txt
python run.py

# 2. Demo data for the tools (fills only empty collections) and test accounts
python scripts/seed_tool_data.py && python scripts/seed_users.py

# 3. Frontend
cd frontend && npm install && npm run dev
```

Configure environment variables via `.env` (see `.env.example`; `MONGO_URI` holds your Atlas password, so keep `.env` out of git: it is already ignored).

## Voice and tracing (Step 5)
`VOICE_ENABLED=true` adds a voice call button: the browser streams 16 kHz microphone audio over one WebSocket, the server
detects the end of speech (Silero VAD), transcribes it (faster-whisper on this machine by default, Groq Whisper optional and
refused in Private mode), answers through the same RAG pipeline with a spoken-style prompt, and speaks the answer sentence by
sentence (Piper, local). Talking over the answer stops it. `OPIK_ENABLED=true` sends one Opik trace per question or voice turn
with a span per step. Measurements: `docs/RESUME_NUMBERS.md`, `docs/PROGRESS.md` ("Step 5").

## Deploying (Step 4)

Two modes, chosen by environment variables, not by code:

| | **Public demo** | **Private mode (self-hosted)** |
|---|---|---|
| Models | Cloud free tiers only: Groq `gpt-oss-20b`, Gemini flash-lite as fallback (`rag_system/models.public.yaml`) | Local `llama3.2:3b` (or 1B) through Ollama, `rag_system/models.yaml` |
| Why | A free 2-vCPU host answers with the 3B in about 158 s per question (measured, see `docs/PROGRESS.md`), so no local model on a free host | Your own machine; nothing leaves it |
| Sign-in | Seeded test accounts only, no sign-up | Same, or turn `AUTH_REQUIRED` off on localhost |
| Documents | Only admins add shared documents; per-user access tags are implemented and tested | Same |

```bash
cp .env.example .env            # fill MONGO_URI, JWT_SECRET, SEED_USERS, GROQ_API_KEY, GEMINI_API_KEY (free tiers)
python scripts/seed_users.py    # makes test accounts, writes them to ~/.apexflow-demo-users.env (never printed)
docker compose up --build       # app + Redis on http://localhost:7860 (MongoDB is your Atlas cluster, no local container)
docker compose --profile private up   # + Ollama for Private mode (PUBLIC_DEMO=false MODELS_CONFIG=rag_system/models.yaml)
docker compose --profile monitoring up # + Prometheus + Grafana (needs deploy/prometheus/metrics_token)
docker compose --profile https up      # + Caddy for HTTPS (set APEXFLOW_HOST, TRUSTED_PROXY_HOPS=1, COOKIE_SECURE=true)
```

The same `Dockerfile` is the Hugging Face Space image (port 7860, uid 1000, embedded Redis). The Space's disk is
ephemeral: accounts are re-seeded from the `SEED_USERS` secret on every start, and uploaded documents are lost on restart.
Secrets (`JWT_SECRET`, `SEED_USERS`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `METRICS_TOKEN`) are only ever set as environment
variables or Space secrets; nothing is baked into the image. After deploying behind a proxy, sign in as admin and open
`/api/admin/client-ip` to check that `TRUSTED_PROXY_HOPS` yields your real address.

## License

MIT — see [LICENSE](LICENSE).


