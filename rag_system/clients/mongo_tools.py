"""Live-data tools for the agentic orchestrator, read straight from MongoDB (collections teammembers, investments, sectors,
consultations: the ones the retired Express API served). Same tool surface the orchestrator and engine always used."""
from __future__ import annotations

import inspect
import re
from typing import Any, Dict, List, Optional

from loguru import logger


def _exact(value: str) -> Dict[str, Any]:
    """Case-insensitive match of the whole value. The input is escaped: the old Express code built a RegExp straight from the
    query string, so a user could send `.*` and read every record."""
    return {"$regex": f"^{re.escape((value or '').strip())}$", "$options": "i"}


def _contains(value: str) -> Dict[str, Any]:
    return {"$regex": re.escape((value or "").strip()), "$options": "i"}


class MongoToolClient:
    """Drop-in for the old BackendApiClient: team_profile, team_insights, investment_profile, investment_insights,
    sector_profile, consultations, plus run_tool / available_tools / tool_names / is_available."""

    def __init__(self, db: Any):
        self._db = db

    # -- reads -----------------------------------------------------------------------------------------------------------
    def is_available(self) -> bool:
        try:
            self._db.command("ping")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("MongoDB tool data unavailable ({})", type(exc).__name__)
            return False

    def _one(self, coll: str, field: str, value: str, projection: Dict[str, int]) -> Optional[Dict[str, Any]]:
        if not (value or "").strip():
            return None
        return self._db[coll].find_one({field: _exact(value)}, {"_id": 0, **projection})

    def team_profile(self, name: str) -> Dict[str, Any] | None:
        return self._one("teammembers", "name", name, {"name": 1, "role": 1, "bio": 1, "personal_quote": 1})

    def team_insights(self, name: str) -> List[Dict[str, Any]] | None:
        doc = self._one("teammembers", "name", name, {"related_insights": 1})
        return None if doc is None else list(doc.get("related_insights") or [])

    def investment_profile(self, company_name: str) -> Dict[str, Any] | None:
        return self._one("investments", "company_name", company_name,
                         {"company_name": 1, "location": 1, "website": 1, "sectors": 1})

    def investment_insights(self, company_name: str) -> List[Dict[str, Any]] | None:
        doc = self._one("investments", "company_name", company_name, {"insights": 1})
        return None if doc is None else list(doc.get("insights") or [])

    def sector_profile(self, sector: str) -> Dict[str, Any] | None:
        return self._one("sectors", "sector", sector, {"sector": 1, "description": 1, "companies": 1, "investment_team": 1})

    def consultations(self, name: str) -> List[Dict[str, Any]] | None:
        if not (name or "").strip():
            return None
        rows = list(self._db["consultations"].find({"consultation_details": _contains(name)}, {"_id": 0}).limit(50))
        return rows or None

    # -- tool surface ----------------------------------------------------------------------------------------------------
    def run_tool(self, tool: str, **kwargs: Any) -> Any:
        handler = self.available_tools().get(tool)
        if handler is None:
            raise ValueError(f"Unsupported backend tool: {tool}")
        # LLM-planned params may carry extras (e.g. "reason"); pass only the schema's args.
        allowed = set(inspect.signature(handler).parameters)
        dropped = sorted(set(kwargs) - allowed)
        if dropped:
            logger.debug("run_tool {}: dropping non-schema args {}", tool, dropped)
        return handler(**{k: v for k, v in kwargs.items() if k in allowed})

    def fetch_entity_data(self, entities: Dict[str, List[str]]) -> Dict[str, Any]:
        """Legacy convenience method kept for compatibility."""
        api_data: Dict[str, Any] = {}
        for person in entities.get("persons", [])[:2]:
            profile, insights = self.team_profile(person), self.team_insights(person)
            if profile is not None:
                api_data[f"team_profile:{person}"] = profile
            if insights is not None:
                api_data[f"team_insights:{person}"] = insights
        for company in entities.get("companies", [])[:2]:
            investment = self.investment_profile(company)
            if investment is not None:
                api_data[f"investment_profile:{company}"] = investment
        for sector in entities.get("sectors", [])[:2]:
            info = self.sector_profile(sector)
            if info is not None:
                api_data[f"sector_profile:{sector}"] = info
        return api_data

    def available_tools(self) -> Dict[str, Any]:
        return {
            "team_profile": self.team_profile,
            "team_insights": self.team_insights,
            "investment_profile": self.investment_profile,
            "investment_insights": self.investment_insights,
            "sector_profile": self.sector_profile,
            "consultations": self.consultations,
        }

    def tool_names(self) -> List[str]:
        return sorted(self.available_tools().keys())
