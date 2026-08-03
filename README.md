# Agentic RAG Platform

A comprehensive, production-grade Retrieval-Augmented Generation (RAG) platform designed for portfolio intelligence, evidence-backed chat, and API-enriched responses.

## Project Description

This platform provides a complete stack for building and querying knowledge bases using advanced agentic workflows:

- **Frontend**: React + TypeScript client (Vite) featuring real-time streaming chat, session history, and interactive panels demonstrating step-by-step tool retrieval tracing.
- **RAG Engine**: Flask + LangChain backend orchestrating vector search (Chroma), lexical search (BM25), cross-encoder reranking, and dynamic API tool-chaining.
- **Backend API**: Express server serving structured entity/portfolio data to enrich assistant responses dynamically.
- **Infrastructure**: Deployment configurations for Docker Compose, Kubernetes, and Terraform.

## Running Locally

To launch the complete application stack:

```bash
# Start all services
docker-compose up --build
```
