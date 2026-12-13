from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

from rag_system.config import AppSettings

_LOGGING_CONFIGURED = False


def _add_request_id(record) -> None:
    """Stamp every log line written while a request is being handled with that request's id."""
    try:
        from flask import g, has_request_context

        if has_request_context() and getattr(g, "request_id", None):
            record["extra"].setdefault("request_id", g.request_id)
            user = getattr(g, "user", None)
            if user is not None:
                record["extra"].setdefault("user_id", user.id)
    except Exception:  # noqa: BLE001 - logging must never raise
        pass


def configure_logging(settings: AppSettings) -> None:
    global _LOGGING_CONFIGURED

    if _LOGGING_CONFIGURED:
        return

    log_file = Path(settings.log_dir) / "rag_system.log"

    logger.remove()
    logger.configure(patcher=_add_request_id)
    if settings.log_json:  # structured: one JSON object per line, request_id in "extra"
        logger.add(sys.stderr, level=settings.log_level, serialize=True)
    else:
        logger.add(sys.stderr, level=settings.log_level)
    logger.add(
        log_file,
        level=settings.log_level,
        rotation=settings.log_rotation,
        retention=settings.log_retention,
        enqueue=True,
    )

    _LOGGING_CONFIGURED = True
