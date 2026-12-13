#!/bin/sh
# Container entrypoint: optional embedded Redis, then gunicorn.
set -eu
if [ "${EMBEDDED_REDIS:-0}" = "1" ]; then
  # in-memory only (the Space's disk is ephemeral anyway), capped, loopback only
  redis-server --bind 127.0.0.1 --port 6379 --save "" --appendonly no \
    --maxmemory 128mb --maxmemory-policy allkeys-lru --daemonize yes >/dev/null
fi
# ONE worker, many threads: sessions, memory and the semantic index live in the process; streams hold a thread each.
exec gunicorn rag_system.server:app -k gthread -w 1 --threads "${THREADS:-16}" \
  -b "0.0.0.0:${PORT:-7860}" --timeout 300 --graceful-timeout 30 --access-logfile - --log-level warning
