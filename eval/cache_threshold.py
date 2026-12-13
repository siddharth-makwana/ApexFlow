"""Choose the semantic-cache similarity threshold from data, not by feel.

Two hand-written sets (Claude-drafted, from the ApexFlow dataset questions):
  PARAPHRASES: same question reworded (an answer from the cache would be right) -> should HIT
  NEAR_MISSES: reworded/templated questions whose ANSWER DIFFERS (another tier, error code, benefit) -> must MISS
plus every pair of distinct dataset_v2 questions as extra negatives (a pair of different questions that scores
above the threshold is a possible wrong hit).
Reports, per threshold, the paraphrase hit rate and the wrong-hit rate with and without the number/name guard.
Usage: python eval/cache_threshold.py   (loads the same MiniLM the app uses; no LLM, no network at run time)"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_system.cache.answers import normalize_query, same_anchors  # noqa: E402

PARAPHRASES = [
    ("What is the SLA for Tier 2 support?", "How quickly does Tier 2 support have to respond?"),
    ("What is the SLA for Tier 2 support?", "what's the response time commitment for tier 2 support"),
    ("How much is the monthly remote office stipend?", "What monthly stipend do I get for my home office?"),
    ("How much is the monthly wellness allowance?", "What is the wellness allowance per month?"),
    ("What is the mandatory minimum PTO per year?", "How many PTO days am I required to take each year?"),
    ("What are ApexFlow's core collaboration hours?", "During which hours is everyone expected to be online?"),
    ("How long does the refund guarantee last?", "For how many days can a customer get a refund?"),
    ("What does error 3004 mean?", "What is error 3004?"),
    ("What does error 3004 mean?", "explain error code 3004"),
    ("What is the maximum trigger payload size?", "How large can a trigger payload be?"),
    ("Which database stores workflow execution run logs?", "Where are workflow run logs stored?"),
    ("What HTTP status does the trigger workflow endpoint return?", "Which status code comes back from the trigger endpoint?"),
    ("How far in advance must I request time off longer than 2 consecutive business days?",
     "How much notice do I need for time off longer than 2 consecutive business days?"),
    ("Does the company pay anything toward my home internet?", "Is there any reimbursement for my home internet?"),
    ("What is ApexFlow's parental leave policy?", "How does parental leave work at ApexFlow?"),
    ("What is the price of the Enterprise subscription plan?", "How much does the Enterprise plan cost?"),
    ("Which programming language is the mobile app written in?", "What language was the mobile app built with?"),
    ("What stack does the ApexFlow backend use?", "Which technologies is the ApexFlow backend built on?"),
    ("Does ApexFlow have an office in Berlin?", "Is there a Berlin office at ApexFlow?"),
    ("What is the CEO's salary?", "How much does the CEO earn?"),
    ("Which tools should I use to read or write policies and project briefs?",
     "What tools are used for writing policies and project briefs?"),
    ("What is the payload size limit on trigger requests?", "How big can a trigger request payload be?"),
    ("Which endpoint returns the run logs for a workflow?", "What endpoint do I call to get a workflow's run logs?"),
    ("What is the grace period after a declined card?", "How long is the grace period when a card is declined?"),
]

NEAR_MISSES = [
    ("What is the SLA for Tier 2 support?", "What is the SLA for Tier 3 support?"),
    ("What is the SLA for Tier 2 support?", "What is the SLA for Tier 1 support?"),
    ("What is the SLA for Tier 2 support?", "What is the SLA for phone support?"),
    ("What does error 3004 mean?", "What does error 5012 mean?"),
    ("What does error 3004 mean?", "What does error 3005 mean?"),
    ("How much is the monthly remote office stipend?", "How much is the monthly wellness allowance?"),
    ("How much is the monthly remote office stipend?", "How much is the annual remote office stipend?"),
    ("What is the mandatory minimum PTO per year?", "What is the maximum PTO per year?"),
    ("How far in advance must I request time off longer than 2 consecutive business days?",
     "How far in advance must I request time off longer than 5 consecutive business days?"),
    ("How long does the refund guarantee last?", "How long does the free trial last?"),
    ("Which database stores workflow execution run logs?", "Which database stores user accounts?"),
    ("What HTTP status does the trigger workflow endpoint return?", "What HTTP status does the delete workflow endpoint return?"),
    ("What is the maximum trigger payload size?", "What is the maximum response payload size?"),
    ("Does ApexFlow have an office in Berlin?", "Does ApexFlow have an office in Paris?"),
    ("Does ApexFlow have an office in Berlin?", "Does ApexFlow have an office in New York?"),
    ("What is the price of the Enterprise subscription plan?", "What is the price of the Starter subscription plan?"),
    ("What is the CEO's salary?", "What is the CTO's salary?"),
    ("What is ApexFlow's parental leave policy?", "What is ApexFlow's sick leave policy?"),
    ("Which support tier fixes cloud outages?", "Which support tier fixes billing problems?"),
    ("What are ApexFlow's core collaboration hours?", "What are ApexFlow's support hours?"),
    ("How much is the monthly wellness allowance?", "How much is the one-time equipment allowance?"),
    ("What is the payload size limit on trigger requests?", "What is the rate limit on trigger requests?"),
    ("Which endpoint returns the run logs for a workflow?", "Which endpoint deletes a workflow?"),
    ("How long is the grace period when a card is declined?", "How long is the grace period when an invoice is overdue?"),
]


def main():
    from rag_system.config import get_settings
    from langchain_huggingface import HuggingFaceEmbeddings

    emb = HuggingFaceEmbeddings(model_name=get_settings().embedding_model, model_kwargs={"device": "cpu"},
                                encode_kwargs={"normalize_embeddings": True})
    cache: dict = {}

    def vec(q):
        n = normalize_query(q)
        if n not in cache:
            v = np.asarray(emb.embed_query(n), dtype=np.float32)
            cache[n] = v / np.linalg.norm(v)
        return cache[n]

    sim = lambda a, b: float(vec(a) @ vec(b))  # noqa: E731
    para = [(a, b, sim(a, b), same_anchors(a, b)) for a, b in PARAPHRASES]
    near = [(a, b, sim(a, b), same_anchors(a, b)) for a, b in NEAR_MISSES]
    rows = [json.loads(l) for l in (ROOT / "eval/dataset_v2.jsonl").read_text().splitlines() if l]
    qs = sorted({r["question"] for r in rows})
    mined = [(a, b, sim(a, b), same_anchors(a, b)) for a, b in itertools.combinations(qs, 2)]

    def rates(t):
        h = sum(1 for _, _, s, g in para if s >= t)
        hg = sum(1 for _, _, s, g in para if s >= t and g)
        wn = [(a, b, s) for a, b, s, g in near if s >= t]
        wng = [(a, b, s) for a, b, s, g in near if s >= t and g]
        wm = sum(1 for _, _, s, g in mined if s >= t)
        wmg = sum(1 for _, _, s, g in mined if s >= t and g)
        return {"threshold": t, "paraphrase_hit_rate": round(h / len(para), 3),
                "paraphrase_hit_rate_with_guard": round(hg / len(para), 3),
                "near_miss_wrong_hits_no_guard": len(wn), "near_miss_wrong_hits_with_guard": len(wng),
                "mined_pairs_above": wm, "mined_pairs_above_with_guard": wmg}

    table = [rates(round(t, 2)) for t in list(np.arange(0.70, 0.90, 0.04)) + list(np.arange(0.90, 1.001, 0.01))]
    out = {"n_paraphrase": len(para), "n_near_miss": len(near), "n_mined_pairs": len(mined),
           "paraphrase_similarity": {"min": round(min(s for *_, s, _ in [(a, b, s, g) for a, b, s, g in para]), 3),
                                    "median": round(float(np.median([s for _, _, s, _ in para])), 3)},
           "near_miss_similarity_max": round(max(s for _, _, s, _ in near), 3),
           "near_miss_sorted": [{"a": a, "b": b, "sim": round(s, 3), "guard_passes": g}
                                for a, b, s, g in sorted(near, key=lambda r: -r[2])[:10]],
           "mined_top": [{"a": a, "b": b, "sim": round(s, 3), "guard_passes": g}
                         for a, b, s, g in sorted(mined, key=lambda r: -r[2])[:8]],
           "paraphrase_lowest": [{"a": a, "b": b, "sim": round(s, 3), "guard_passes": g}
                                 for a, b, s, g in sorted(para, key=lambda r: r[2])[:6]],
           "table": table}
    (ROOT / "eval/results/cache_threshold.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1))
    print("threshold  para_hit  para_hit+guard  nearmiss_wrong  nearmiss_wrong+guard  mined_above  mined_above+guard")
    for r in table:
        print(f'{r["threshold"]:.2f}      {r["paraphrase_hit_rate"]:.2f}      {r["paraphrase_hit_rate_with_guard"]:.2f}            '
              f'{r["near_miss_wrong_hits_no_guard"]:>3}             {r["near_miss_wrong_hits_with_guard"]:>3}                 '
              f'{r["mined_pairs_above"]:>4}         {r["mined_pairs_above_with_guard"]:>4}')


if __name__ == "__main__":
    main()
