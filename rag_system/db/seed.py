"""Demo tool data (the ApexFlow team, client accounts, sectors and support sessions) for the four collections the live-data tools read.
A port of the retired Express seed. It only fills a collection that is EMPTY and never deletes: the old Express seed wiped all four
collections on every start, which is not something to do to a cloud database."""
from __future__ import annotations

import random
import re
from typing import Any, Dict

TEAM = [
    {"name": "Siddharth Makwana", "role": "CEO & Founder",
     "bio": "Founder and CEO of ApexFlow Technologies. Passionate about automating remote workflows and building highly productive distributed teams.",
     "personal_quote": "Complexity is the enemy of execution; simple automation solves everything.",
     "related_insights": [
         {"title": "The Future of Asynchronous Team Collaboration", "date": "2026-05-12", "link": "https://apexflow.io/blog/future-async"},
         {"title": "ApexFlow Funding Round Series A Announcement", "date": "2026-01-20", "link": "https://apexflow.io/blog/series-a"}]},
    {"name": "Sarah Jenkins", "role": "VP of Engineering",
     "bio": "VP of Engineering at ApexFlow. Former tech lead at Slack. Specializes in building highly scalable, fault-tolerant event-driven backend systems.",
     "personal_quote": "Code quality and automation go hand-in-hand.",
     "related_insights": [
         {"title": "Scaling a Redis-backed Task Queue for Workflow Automation", "date": "2026-04-05", "link": "https://apexflow.io/blog/scaling-redis-queue"},
         {"title": "Migrating database layers from Postgres to Distributed Mongo", "date": "2025-11-18", "link": "https://apexflow.io/blog/postgres-to-mongo"}]},
    {"name": "Marcus Vance", "role": "Customer Success Lead",
     "bio": "Customer Success Lead at ApexFlow. Over 8 years of support leadership experience. Dedicated to providing world-class developer and customer onboarding.",
     "personal_quote": "Every support ticket is an opportunity to improve our product.",
     "related_insights": [
         {"title": "How We Achieved a 98% CSAT Score for Developer Products", "date": "2026-06-01", "link": "https://apexflow.io/blog/achieving-high-csat"},
         {"title": "A Guide to Support Tiering for SaaS Companies", "date": "2025-09-14", "link": "https://apexflow.io/blog/support-tiering"}]},
    {"name": "Elena Rostova", "role": "Lead Product Manager",
     "bio": "Lead Product Manager at ApexFlow. Focuses on user-centric workflow builders, drag-and-drop interfaces, and seamless third-party integrations.",
     "personal_quote": "Users shouldn't have to write code to automate their jobs.",
     "related_insights": [
         {"title": "Designing the ApexFlow 2.0 Drag-and-Drop Visual Builder", "date": "2026-02-10", "link": "https://apexflow.io/blog/visual-builder-design"},
         {"title": "Why Pre-built Connectors Beat Custom API Scripts Every Time", "date": "2025-12-05", "link": "https://apexflow.io/blog/prebuilt-connectors-vs-scripts"}]},
]

CLIENTS = ["LinearHub", "DesignFlow", "EduStream", "FinSecure", "HealthGrid", "EcomForge", "CloudPulse", "DataVibe", "TalentFlow", "ScaleOps"]
LOCATIONS = ["San Francisco, CA", "New York, NY", "Austin, TX", "Seattle, WA", "Boston, MA", "Denver, CO", "Chicago, IL", "London, UK", "Berlin, DE", "Toronto, ON"]
SECTOR_NAMES = ["Developer Tools", "Project Management", "Messaging & Collaboration", "CRM & Sales", "HR & Productivity"]
SECTORS = [
    {"sector": "Developer Tools", "description": "Automations related to Git, code reviews, container pipelines, and monitoring tools.",
     "companies": ["GitHub", "GitLab", "Datadog", "Docker"], "investment_team": ["Sarah Jenkins", "Siddharth Makwana"]},
    {"sector": "Project Management", "description": "Automations related to ticket creation, sprint tracking, roadmap updates, and document sharing.",
     "companies": ["Jira", "Asana", "Trello", "Monday.com"], "investment_team": ["Elena Rostova", "Sarah Jenkins"]},
    {"sector": "Messaging & Collaboration", "description": "Automations related to real-time chat, notifications, channel announcements, and emails.",
     "companies": ["Slack", "Microsoft Teams", "Discord", "Gmail"], "investment_team": ["Sarah Jenkins", "Marcus Vance"]},
    {"sector": "CRM & Sales", "description": "Automations related to lead synchronization, contract updates, billing events, and client records.",
     "companies": ["Salesforce", "HubSpot", "Stripe", "Pipedrive"], "investment_team": ["Siddharth Makwana", "Marcus Vance"]},
    {"sector": "HR & Productivity", "description": "Automations related to onboarding pipelines, PTO logs, timesheet entry, and document signing.",
     "companies": ["BambooHR", "Gusto", "Notion", "DocuSign"], "investment_team": ["Elena Rostova", "Marcus Vance"]},
]
SCENARIOS = [
    "Onboarding kick-off call and visual builder walk-through.",
    "Troubleshooting Slack OAuth connection issues and custom payload routing.",
    "API integration custom webhook setup for target client app.",
    "Diagnosing and resolving cyclic trigger loop error (Error 3004).",
    "Optimizing workflow execution logs for high-frequency runs.",
    "Designing custom Webhook trigger templates with conditional branching.",
]
_EXTRA_A = ["Nova", "Brick", "Pixel", "Orbit", "Quill", "Harbor", "Summit", "Vertex", "Lumen", "Cobalt", "Atlas", "Ember", "Fable", "Glint", "Helix"]
_EXTRA_B = ["Systems", "Labs", "Cloud", "Works", "Logic", "Dynamics", "Networks", "Analytics", "Robotics", "Health"]


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def build_clients(n: int = 100, rng: random.Random | None = None):
    rng = rng or random.Random(7)
    seen, out = set(CLIENTS), []
    for i in range(n):
        if i < len(CLIENTS):
            name = CLIENTS[i]
        else:
            while True:
                name = f"{rng.choice(_EXTRA_A)}{rng.choice(_EXTRA_B)}"
                if name not in seen:
                    seen.add(name)
                    break
        slug = _slug(name)
        out.append({
            "company_name": name, "location": LOCATIONS[i % len(LOCATIONS)], "website": f"https://{slug}.com",
            "sectors": [SECTOR_NAMES[i % 5], SECTOR_NAMES[(i + 1) % 5]],
            "insights": [{"date": f"2026-0{1 + (i + k) % 9}-1{k}", "title": f"ApexFlow Integration setup completed for {name} - Phase {k + 1}",
                          "url": f"https://apexflow.io/clients/case-{slug}-{k + 1}"} for k in range(3)],
        })
    return out


def build_consultations(n: int = 150, rng: random.Random | None = None):
    rng = rng or random.Random(11)
    return [{"date": f"2026-0{rng.randint(1, 9)}-{rng.randint(10, 28)}", "company_name": (c := rng.choice(CLIENTS)),
             "consultation_details": f"{rng.choice(SCENARIOS)} Session with {c}.", "hours": rng.randint(1, 6)} for _ in range(n)]


def seed_tool_data(db: Any) -> Dict[str, str]:
    """Fill each EMPTY tool collection. Returns {collection: 'seeded N' | 'kept M existing'}."""
    plan = {"teammembers": TEAM, "investments": build_clients(), "sectors": SECTORS, "consultations": build_consultations()}
    result: Dict[str, str] = {}
    for name, rows in plan.items():
        have = db[name].count_documents({})
        if have:
            result[name] = f"kept {have} existing"
        else:
            db[name].insert_many([dict(r) for r in rows])
            result[name] = f"seeded {len(rows)}"
    return result
