"""Fill the live-data collections (teammembers, investments, sectors, consultations) in MongoDB with the ApexFlow demo data.
Only fills EMPTY collections; never deletes. Needs MONGO_URI in .env.   Usage: python scripts/seed_tool_data.py [--status]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_system.config import AppSettings  # noqa: E402
from rag_system.db import connect  # noqa: E402
from rag_system.db.mongo import TOOL_COLLECTIONS  # noqa: E402
from rag_system.db.seed import seed_tool_data  # noqa: E402

db = connect(AppSettings())
if db is None:
    sys.exit("MONGO_URI is not set (put it in .env)")
if "--status" in sys.argv:
    existing = set(db.list_collection_names())
    for name in (*TOOL_COLLECTIONS, "auth_users", "auth_refresh", "chat_sessions", "chat_memory"):
        print(f"{name}: {db[name].count_documents({}) if name in existing else 'absent'}")
else:
    for name, outcome in seed_tool_data(db).items():
        print(f"{name}: {outcome}")
