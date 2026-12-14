# ApexFlow: an agentic RAG copilot with local and cloud models, live-data tools and voice

Ask questions about company documents and live company data. ApexFlow retrieves the right passages (dense + BM25 search,
then a cross-encoder rerank), calls tools against MongoDB when a question is about people or accounts, and answers with
the sources attached. Models are free-tier cloud (Groq, Gemini) or a local Ollama model in **Private mode**, behind one
config-driven registry with automatic fallback.

**Demo video (about 2 minutes, silent, with captions):** [`docs/media/apexflow-walkthrough.mp4`](docs/media/apexflow-walkthrough.mp4)

![ApexFlow answering a question with cited sources](docs/media/apexflow-demo.gif)

| | |
|---|---|
| ![Home](docs/media/01-home.png) **Home.** Starter questions, per-chat strategy and model pickers. | ![Answer with sources](docs/media/02-answer-with-sources.png) **Grounded answer.** Every source card shows the passage and its rerank score. |
| ![Tool calls](docs/media/03-tool-calls-run-tab.png) **Live-data tools.** The Run tab lists the MongoDB tool calls behind an answer. | ![Models and strategies](docs/media/04-models-and-strategies.png) **Ten retrieval strategies** switchable per chat, plus Private mode. |
| ![Dark theme](docs/media/05-dark-theme.png) **Light and dark themes.** | ![Voice panel](docs/media/06-voice-panel.png) **Voice mode** (speech in, spoken answer out, barge-in). The screenshot shows the panel; no microphone was used. |

The screenshots and video were captured from a real run (Groq free tier, local retrieval) with test data only.

## What is in it

- **Hybrid retrieval.** ChromaDB embeddings plus BM25 keyword search, fused, then reranked with a cross-encoder. Per-user
  access tags are applied inside the retrieval filter, so one user's private documents never reach another user's prompt.
- **Ten switchable retrieval strategies**, chosen per chat from the UI: the default pipeline, semantic, multi-query,
  decomposed, base RAG, BM25, hybrid BM25, reranker, HyDE and summarization. Access rules, caching, rate limits, guardrails,
  tracing and voice work with all of them. Switching is a feature; **no quality comparison between strategies was run**.
- **Agentic tools.** The model can call tools (team profiles, investments, sectors, consultations) that read MongoDB.
- **Model registry with fallback.** One YAML file lists the models (Groq `gpt-oss-20b`, Gemini flash-lite, local Llama
  through Ollama). A failing provider falls over to the next one; Private mode forces local models only.
- **Streaming.** Typed SSE token streaming (REST) or Socket.IO, with a client-side frame pacer.
- **Conversation memory.** Rolling summaries and recent turns, stored in MongoDB so they survive restarts.
- **Production layer.** JWT auth with seeded accounts only (no open sign-up), role-based document access, Redis rate
  limits that fail closed, exact and semantic answer caching, guardrails, Prometheus metrics.
- **Voice.** One WebSocket: 16 kHz microphone audio in, voice-activity detection, speech-to-text (faster-whisper locally, or
  Groq Whisper outside Private mode), the same RAG pipeline, sentence-by-sentence text-to-speech (Piper), and barge-in.
- **Tracing and evaluation.** Optional per-step Opik traces (off by default); an evaluation suite with a CI gate (see below).

```mermaid
flowchart LR
  UI["React + MUI chat UI<br/>REST/SSE, Socket.IO, voice WebSocket"] --> API["Flask API<br/>auth, rate limits, guardrails"]
  API --> Cache[("Redis<br/>cache + limits")]
  API --> Engine["RAG engine<br/>Chroma + BM25, rerank,<br/>10 strategies"]
  Engine --> Router["Model registry<br/>Groq, Gemini, Ollama<br/>fallback + Private mode"]
  Engine --> Tools["Tools"] --> Mongo[("MongoDB Atlas<br/>accounts, sessions,<br/>summaries, tool data")]
  API --> Mongo
  API -.-> Opik["Opik traces (optional)"]
```

## Run it

You need your own free keys: a [Groq](https://console.groq.com) key (and optionally a [Gemini](https://aistudio.google.com)
key) for the cloud models. Nothing here uses a paid tier. The first start downloads the embedding and reranker models.

### Option A: Docker (app + Redis)

```bash
cp .env.example .env     # set JWT_SECRET (32+ random characters), GROQ_API_KEY, and MONGO_URI (see below)
python scripts/seed_users.py   # creates 3 test accounts in your Atlas db; the logins go to ~/.apexflow-demo-users.env (not printed)
docker compose up --build      # http://localhost:7860
docker compose --profile private up --build   # also starts Ollama for Private mode (local models only)
```

`MONGO_URI` is a free [MongoDB Atlas](https://www.mongodb.com/atlas) (M0) connection string. There is no Mongo container.
Put it in `.env` only; it is git-ignored. The Docker image requires sign-in: use one of the seeded test accounts
(open `~/.apexflow-demo-users.env` for the logins; there is no open sign-up).

### Option B: run natively, no Atlas needed

Python 3.9 or newer (CI uses 3.10, the Docker image 3.11) and Node 18 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt     # dev file adds mongomock for the in-memory database
(cd frontend && npm install && npm run build)
export GROQ_API_KEY=...                       # free tier
MONGO_URI=memory:// STATIC_DIR=frontend/dist MODELS_CONFIG=rag_system/models.public.yaml PORT=7860 python run.py
```

Open http://localhost:7860. `MONGO_URI=memory://` uses an in-process database that is seeded with the demo tool data and
forgotten on exit; use an Atlas string to keep accounts and chats. Sign-in is off by default when running natively. For
local models install [Ollama](https://ollama.ai), pull `llama3.2:3b`, and use `MODELS_CONFIG=rag_system/models.yaml`.

For frontend development run `cd frontend && npm run dev` (port 3000, proxies `/api` to a backend on port 5001).

### Voice

Set `VOICE_ENABLED=true` (the Docker image already contains the speech models). Browsers only allow the microphone on
`localhost` or HTTPS. Speech-to-text runs on your machine by default; Groq Whisper is optional and refused in Private mode.

## Tests and evaluation

```bash
python -m pytest tests -q          # unit and integration tests (in-memory Mongo, fake Redis, stub models)
cd frontend && npm test && npx tsc --noEmit
```

- **CI** (`.github/workflows/eval-smoke.yml`) runs the tests plus a deterministic retrieval regression gate that needs no
  model and no secrets. It was checked by deliberately breaking retrieval and watching the job fail.
- **Evaluation set** in `eval/`: single-turn and multi-turn cases written from Claude-simulated personas (LLM-drafted,
  not real users; part of the set hand-verified), scored with Opik metrics and a judge calibrated against hand labels.
- **Every measured number** (latency, accuracy, cache hit rate, voice timings, what was *not* measured) is in
  [`docs/RESUME_NUMBERS.md`](docs/RESUME_NUMBERS.md), with the result file behind each. The history of the work, decisions
  and failed attempts is in [`docs/PROGRESS.md`](docs/PROGRESS.md).

## Limits

- **Not deployed.** It runs locally or in Docker. A hosted demo was considered and dropped because a free host cannot run the
  local model; nothing is hosted publicly.
- The knowledge base is three short documents (`backend/documents/`), so retrieval metrics saturate and say little about
  large corpora. Tool data is demo data.
- Test users are Claude-simulated; there are no real users. Voice was measured with synthetic speech, not recorded people.
- Retrieval strategies are switchable but were not compared against each other.
- In the cloud-only configuration the rolling summary cannot be folded (summaries run on a local model).

## Layout

| Path | What |
|---|---|
| `rag_system/` | Flask + Socket.IO service: engine, strategies, model registry, auth, memory, voice, tools, tracing |
| `rag_system/db/` | MongoDB connection and demo-data seed |
| `frontend/` | React + TypeScript + MUI chat UI (`src/components/shell/` is the new layout) |
| `eval/` | datasets, scoring scripts, load and abuse tests, result files |
| `tests/` | pytest suite |
| `scripts/` | seed accounts and tool data |
| `backend/documents/` | the knowledge-base text files |
| `docs/` | measured numbers, progress log, screenshots and video (`docs/media/`) |

## License

MIT, see [LICENSE](LICENSE).
