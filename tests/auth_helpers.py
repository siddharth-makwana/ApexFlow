"""Shared builders for the Step 4 API tests: a real Flask app and ChatService with a fake engine (no LLM, no models)."""
from types import SimpleNamespace

from argon2 import PasswordHasher

from rag_system.api import create_app
from rag_system.config import AppSettings
from rag_system.services.chat_service import ChatService

SECRET = "t" * 48
# Same algorithm (argon2id), minimal cost, so the suite stays fast. Production uses the library defaults.
FAST_HASHER = PasswordHasher(time_cost=1, memory_cost=1024, parallelism=1)


class FakeEngine:
    """Stands in for the RAG engine: records who asked and what they were allowed to see."""

    def __init__(self):
        self.calls = []
        self.uploads = []
        self.memory = SimpleNamespace(has_history=lambda s: False)

    def query(self, q, strategy=None, session_id=None, user_id=None, **kw):
        self.calls.append({"q": q, "strategy": strategy, "session_id": session_id, "user_id": user_id, **kw})
        return {"response": f"answer to {q}", "sources": [], "metadata": {}, "api_chain_trace": []}

    def forget_session(self, session_id):
        pass

    def commit_turn(self, *a):
        pass

    def ingest_uploaded_file(self, path, owner=None, **kw):
        self.uploads.append((path, owner))
        return 3


def make_app(tmp_path, redis_client=None, **overrides):
    cfg = dict(
        auth_required=True, jwt_secret=SECRET, mongo_uri="memory://", log_dir=str(tmp_path / "logs"),
        upload_folder=str(tmp_path / "up"), vector_persist_directory=str(tmp_path / "chroma"),
        enable_rate_limit=False,
        seed_users="admin@x.test:adminpass-12345:admin;alice@x.test:alicepass-12345:user;bob@x.test:bobpass-123456:user",
    )
    cfg.update(overrides)
    settings = AppSettings(_env_file=None, **cfg)
    service = ChatService(settings)
    engine = FakeEngine()
    service._engine = engine
    app, socketio = create_app(settings, chat_service=service, redis_client=redis_client, password_hasher=FAST_HASHER)
    app.config["TESTING"] = True
    return app, socketio, service, engine, settings


def login(client, email, password):
    return client.post("/auth/login", json={"email": email, "password": password})
