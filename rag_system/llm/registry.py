from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from rag_system.llm.types import ModelSpec

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "models.yaml"


class ModelRegistry:
    """models.yaml -> ModelSpec list. Reloads when the file's mtime changes."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path or os.environ.get("MODELS_CONFIG", DEFAULT_PATH))
        self._lock = threading.Lock()
        self._mtime = 0.0
        self._models: Dict[str, ModelSpec] = {}
        self._providers: Dict[str, Dict[str, Any]] = {}
        self._default: Optional[str] = None
        self.reload()

    def reload(self) -> None:
        """Parse the file; on any error keep serving the previous good config."""
        with self._lock:
            raw = yaml.safe_load(self.path.read_text()) or {}
            models: Dict[str, ModelSpec] = {}
            for entry in raw.get("models", []):
                spec = ModelSpec(**entry)
                models[spec.id] = spec
            self._providers = raw.get("providers", {})
            self._models = models
            self._default = raw.get("default") or next(iter(models), None)
            self._mtime = self.path.stat().st_mtime

    def refresh_if_changed(self) -> bool:
        try:
            if self.path.stat().st_mtime != self._mtime:
                self.reload()
                return True
        except Exception:  # bad edit must never take the service down
            from loguru import logger

            logger.exception("models.yaml reload failed; keeping previous config")
        return False

    # -- queries -----------------------------------------------------------
    def get(self, model_id: str) -> Optional[ModelSpec]:
        self.refresh_if_changed()
        return self._models.get(model_id)

    def provider_config(self, name: str) -> Dict[str, Any]:
        return self._providers.get(name, {})

    @property
    def default_id(self) -> Optional[str]:
        self.refresh_if_changed()
        return self._default

    def list(self, private: bool = False, include_disabled: bool = False) -> List[ModelSpec]:
        self.refresh_if_changed()
        return [
            m for m in self._models.values()
            if (m.enabled or include_disabled) and (m.local or not private)
        ]
