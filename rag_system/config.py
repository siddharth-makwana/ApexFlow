from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Set

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Runtime configuration for the RAG API service."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"  # old .env files carry retired keys
    )

    app_name: str = "RAG AI Portfolio Support"
    api_version: str = "v1"
    environment: str = "development"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 5000
    secret_key: str = "dev-secret-key-change-in-production"

    cors_origins: List[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5000"]
    )
    max_content_length_mb: int = 16
    upload_folder: str = "uploads"

    mongo_uri: str = Field(default="", repr=False)  # MongoDB Atlas connection string, from .env (never commit, never log). Empty = no MongoDB (see docs/PROGRESS.md)
    mongo_db: str = ""  # database name; empty = the one in the URI, else "rag_db"
    mongo_timeout_ms: int = 5000
    static_dir: str = ""  # a built frontend (frontend/dist) to serve from this process; empty = API only
    api_gateway_token: str = ""
    enable_gateway_auth: bool = False

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "llama2"
    llm_temperature: float = 0.7  # set LLM_TEMPERATURE=0 for reproducible evals
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    similarity_threshold: float = 0.7
    # Cross-encoder logit below which a chunk is treated as unrelated (0 = relevance flips).
    min_relevance_score: float = 0.0
    # Below this the best chunk is clearly unrelated: decline outright.
    hard_irrelevance_score: float = -7.0
    # A weak best score (< min_relevance_score) still grounds an answer unless more than this fraction of the
    # question's salient words are absent from every retrieved chunk. 0.0 = any missing word declines (Step 2).
    max_missing_term_fraction: float = 0.5

    # Hybrid fusion: weighted reciprocal-rank fusion over (dense, BM25). dense_weight 0 = BM25 only, 1 = dense only.
    hybrid_dense_weight: float = 0.5
    hybrid_rrf_c: int = 60
    # Which retrieved chunks reach the prompt: always the best `context_min_chunks`, plus any other chunk whose
    # reranker score is within `context_score_margin` of the best (0 = keep all). Cuts the noise chunks a 1B model mixes in.
    context_min_chunks: int = 2
    context_score_margin: float = 9.0
    answer_split_parts: bool = False  # list the sub-questions of a compound question in the prompt
    answer_prompt_version: str = "v2"  # v1 = Step 2 prompt (kept so before/after is reproducible)
    enable_reranking: bool = True
    enable_hybrid_search: bool = True

    vector_persist_directory: str = "chroma_db"
    vector_collection_name: str = "rag_documents"

    memory_key: str = "chat_history"
    max_memory_length: int = 10
    # Conversation memory (Step 2): rolling = summary + recent turns, full = verbatim, off = none.
    memory_mode: str = "rolling"
    memory_history_budget: int = 500  # tokens of verbatim recent turns before older ones are summarised
    memory_rewrite_followups: bool = True
    memory_rewrite_mode: str = "concat"  # concat | llm (previous question + follow-up, no model call)
    memory_long_term_facts: bool = True
    max_session_messages: int = 100
    max_query_chars: int = 4000
    response_cache_size: int = 200
    # --- Step 4: caching
    answer_cache_enabled: bool = True
    answer_cache_ttl_seconds: int = 900
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.97  # above every near-miss measured (max 0.96); see eval/cache_threshold.py
    cache_replay_chunk_chars: int = 40  # cached answers replay through the same SSE stream, in paced chunks
    cache_replay_delay_ms: int = 8

    log_dir: str = "logs"
    log_level: str = "INFO"
    log_rotation: str = "500 MB"
    log_retention: str = "10 days"

    websocket_chunk_size: int = 60
    websocket_chunk_delay_seconds: float = 0.03
    enable_rate_limit: bool = True
    rate_limit_requests_per_minute: int = 60

    # --- Step 4: guardrails and observability
    max_json_body_bytes: int = 32768  # chat/auth/session JSON bodies; uploads have max_content_length_mb
    max_answer_chars: int = 4000
    output_canaries: str = ""  # comma-separated strings that must never appear in an answer
    metrics_token: str = ""  # lets a Prometheus scraper read /metrics; admins can always read it
    log_json: bool = False  # one JSON object per log line (the Docker image turns this on)

    # --- Step 4: shared state and limits
    opik_enabled: bool = False  # send one Opik trace per answered question (and per voice turn)
    opik_url: str = "http://localhost:5173/api"  # from inside Docker use http://host.docker.internal:5173/api
    opik_project: str = "apexflow-live"
    opik_workspace: str = ""
    opik_queue_size: int = 200
    voice_enabled: bool = False
    voice_config: str = "rag_system/voice.yaml"
    voice_models_dir: str = "data/voice_models"
    voice_ticket_ttl_seconds: int = 30
    voice_end_silence_ms: int = 600  # silence that ends an utterance (also the floor on end-of-speech -> first audio)
    voice_max_utterance_seconds: float = 20.0
    voice_max_call_seconds: int = 300
    voice_max_turns_per_call: int = 40
    voice_max_concurrent_calls: int = 4
    voice_max_frame_bytes: int = 65536
    voice_lead_seconds: float = 1.5  # send audio at most this far ahead of when it plays, so a barge-in has something to cancel
    redis_timeout_seconds: float = 1.0  # a slower Redis counts as down (cloud limits then fail closed)
    redis_url: str = ""  # empty = in-process state (dev, tests); the Docker image points this at its own Redis
    # Cloud models spend a free quota (Groq free: 30 req/min, 1,000 req/day), so they get tighter limits.
    chat_cloud_per_user_per_minute: int = 6
    chat_cloud_per_ip_per_minute: int = 10
    chat_local_per_user_per_minute: int = 20
    chat_local_per_ip_per_minute: int = 30
    cloud_global_per_minute: int = 24  # under Groq's 30/min
    cloud_daily_per_user: int = 60
    cloud_daily_budget: int = 800  # 80% of Groq's 1,000/day; the shared key is also used for evals
    max_stream_seconds: int = 120

    # --- Step 4: authentication (off by default so local dev and the eval scripts keep working; the Docker image sets it on)
    auth_required: bool = False
    jwt_secret: str = ""  # >= 32 chars when auth_required; never commit one
    access_token_ttl_seconds: int = 900
    refresh_token_ttl_seconds: int = 7 * 86400
    seed_users: str = ""  # "email:password:role;..." applied at boot (the Space's disk is ephemeral); keep it in a secret
    allow_registration: bool = False  # open sign-up is OFF: accounts come from scripts/seed_users.py
    cookie_secure: bool = False  # True behind HTTPS
    trusted_proxy_hops: int = 0  # reverse proxies in front of us; 0 = use the socket address, ignore X-Forwarded-For
    login_attempts_per_ip: int = 10  # per 15 minutes
    login_attempts_per_email: int = 5  # per 15 minutes
    # Public demo switch: cloud model is the default and local models are hidden and refused. Self-hosters leave it off.
    public_demo: bool = False
    public_demo_model: str = "groq-gpt-oss"
    allow_user_uploads: bool = False  # public demo: only admins manage documents

    allowed_upload_extensions: Set[str] = Field(
        default_factory=lambda: {"txt", "pdf", "docx", "md"}
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | List[str]) -> List[str]:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @model_validator(mode="after")
    def validate_auth_configuration(self) -> "AppSettings":
        if self.enable_gateway_auth and not self.api_gateway_token:
            raise ValueError(
                "enable_gateway_auth is true but api_gateway_token is not set"
            )
        if self.auth_required and len(self.jwt_secret) < 32:
            raise ValueError("auth_required is true but jwt_secret is missing or shorter than 32 characters")
        return self

    @property
    def max_content_length_bytes(self) -> int:
        return self.max_content_length_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        Path(self.upload_folder).mkdir(parents=True, exist_ok=True)
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        Path(self.vector_persist_directory).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings()
