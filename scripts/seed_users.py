"""Create the test accounts (no open sign-up exists). Passwords are generated, written to a 0600 file OUTSIDE the
repo, and never printed. Usage:
  python scripts/seed_users.py --out ~/.apexflow-demo-users.env      (needs MONGO_URI in .env)
The output file holds a ready-to-paste SEED_USERS value for the Space secret and plain credentials for you."""
import argparse
import os
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_system.auth import AuthService, AuthStore  # noqa: E402
from rag_system.config import AppSettings  # noqa: E402
from rag_system.db import connect  # noqa: E402

ACCOUNTS = [("admin@apexflow.test", "admin"), ("tester1@apexflow.test", "user"), ("tester2@apexflow.test", "user")]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.expanduser("~/.apexflow-demo-users.env"))
ap.add_argument("--rotate", action="store_true", help="generate new passwords even if the output file exists")
a = ap.parse_args()

out = Path(a.out)
if out.exists() and not a.rotate:
    sys.exit(f"{out} exists; pass --rotate to replace the passwords")
creds = [(email, secrets.token_urlsafe(18), role) for email, role in ACCOUNTS]
db = connect(AppSettings())
if db is None:
    sys.exit("MONGO_URI is not set (put it in .env)")
svc = AuthService(AuthStore(db), secrets.token_urlsafe(48))  # secret unused here: only hashing
for email, pw, role in creds:
    svc.upsert_user(email, pw, role)
spec = ";".join(f"{e}:{p}:{r}" for e, p, r in creds)
fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as fh:
    fh.write("# Test accounts for ApexFlow (not real users). Keep private.\n")
    for e, p, r in creds:
        fh.write(f"# {r}: {e} / {p}\n")
    fh.write(f"export SEED_USERS='{spec}'\n")
print(f"Seeded {len(creds)} accounts in MongoDB: {', '.join(e for e, _, _ in creds)}")
print(f"Credentials written to {out} (mode 600). Passwords are not printed.")
