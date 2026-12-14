import mongomock
import pytest

from rag_system.clients import MongoToolClient


@pytest.fixture()
def db():
    d = mongomock.MongoClient()["t"]
    d.teammembers.insert_many([
        {"name": "Sarah Jenkins", "role": "VP of Engineering", "bio": "b", "personal_quote": "q",
         "related_insights": [{"title": "T", "date": "2026-01-01", "link": "l"}]},
        {"name": "Elena Rostova", "role": "PM", "bio": "b2", "personal_quote": "q2", "related_insights": []},
    ])
    d.investments.insert_one({"company_name": "LinearHub", "location": "SF", "website": "https://linearhub.com",
                              "sectors": ["Developer Tools"], "insights": [{"date": "d", "title": "t", "url": "u"}]})
    d.sectors.insert_one({"sector": "CRM & Sales", "description": "x", "companies": ["Stripe"], "investment_team": ["A"]})
    d.consultations.insert_many([
        {"date": "d", "company_name": "LinearHub", "consultation_details": "Onboarding call for LinearHub.", "hours": 2},
        {"date": "d", "company_name": "Other", "consultation_details": "Webhook (v2) setup.", "hours": 1},
    ])
    return d


def test_profile_is_case_insensitive_and_hides_internals(db):
    p = MongoToolClient(db).team_profile("sarah jenkins")
    assert p == {"name": "Sarah Jenkins", "role": "VP of Engineering", "bio": "b", "personal_quote": "q"}  # no _id, no insights


def test_insights_and_missing(db):
    c = MongoToolClient(db)
    assert c.team_insights("Sarah Jenkins")[0]["title"] == "T"
    assert c.team_insights("Nobody") is None
    assert c.investment_insights("linearhub")[0]["url"] == "u"
    assert c.investment_profile("LinearHub")["sectors"] == ["Developer Tools"] and "insights" not in c.investment_profile("LinearHub")


def test_sector_and_consultations(db):
    c = MongoToolClient(db)
    assert c.sector_profile("crm & sales")["companies"] == ["Stripe"]
    rows = c.consultations("linearhub")
    assert len(rows) == 1 and "_id" not in rows[0]
    assert c.consultations("nobody") is None


def test_regex_input_is_escaped(db):
    c = MongoToolClient(db)
    assert c.team_profile(".*") is None  # the old Express API turned this into "every member"
    assert c.consultations(".*") is None
    assert c.consultations("(v2)") is not None  # metacharacters match literally
    assert c.team_profile("") is None and c.consultations("  ") is None


def test_run_tool_drops_extra_args_and_rejects_unknown(db):
    c = MongoToolClient(db)
    assert c.run_tool("team_profile", name="Elena Rostova", reason="why")["role"] == "PM"
    with pytest.raises(ValueError):
        c.run_tool("scrape_page", url="x")
    with pytest.raises(TypeError):
        c.run_tool("team_profile", reason="x")
    assert "scrape_page" not in c.tool_names()


def test_seed_only_fills_empty_collections_and_tools_read_it():
    from rag_system.db.seed import seed_tool_data

    d = mongomock.MongoClient()["s"]
    d.sectors.insert_one({"sector": "Mine", "description": "keep me", "companies": [], "investment_team": []})
    out = seed_tool_data(d)
    assert out["sectors"].startswith("kept") and d.sectors.count_documents({}) == 1  # never overwrites existing data
    assert out["teammembers"] == "seeded 4" and out["investments"] == "seeded 100" and out["consultations"] == "seeded 150"
    c = MongoToolClient(d)
    assert c.team_profile("siddharth makwana")["role"] == "CEO & Founder"
    assert c.investment_profile("LinearHub")["website"] == "https://linearhub.com"
    assert seed_tool_data(d)["teammembers"].startswith("kept")  # idempotent
