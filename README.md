# RAG-LangChain-AI-System

A local, agentic RAG (Retrieval-Augmented Generation) system that answers questions from uploaded documents using hybrid retrieval and a locally-run LLM.

## What it does

- Ingests documents (PDF, DOCX, PPTX, XLSX, HTML, Markdown) and chunks them for retrieval.
- Combines semantic search (ChromaDB + sentence-transformer embeddings) with keyword search (BM25) for hybrid retrieval, then reranks results with a cross-encoder.
- Runs inference locally via Ollama, so no data leaves the machine and there's no per-call API cost.
- Includes an orchestration layer that lets the model call backend API endpoints mid-conversation to pull live data, rather than answering from static document context alone.

## Stack

- **`rag_system/`** — Python (Flask + Socket.IO) service handling ingestion, embeddings, hybrid retrieval, reranking, and the LLM/orchestration layer. Built with LangChain, ChromaDB, FAISS, and `rank-bm25`.
- **`backend/`** — Node.js/Express + TypeScript API (MongoDB via Mongoose) serving supporting data endpoints that the RAG layer can call as tools.
- **`frontend/`** — React + TypeScript (Vite, MUI) chat interface.

## Running locally

Requires Python 3.10+, Node 18+, and [Ollama](https://ollama.ai) running locally.

```bash
# 1. RAG service
pip install -r requirements.txt
python run.py

# 2. Backend API
cd backend && npm install && npm run dev

# 3. Frontend
cd frontend && npm install && npm run dev
```

Configure environment variables via `.env` (see `backend/.env.example` for the backend's required keys).

## License

MIT — see [LICENSE](LICENSE).


