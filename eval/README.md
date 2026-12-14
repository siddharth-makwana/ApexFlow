# Evaluation

`dataset.jsonl` has 30 cases written from `backend/documents`: 12 lookup, 6 multi-doc, 6 tool-calling,
6 unanswerable. They were drafted by Claude and are **not yet hand-verified**.
Retrieval is scored deterministically: a case passes Recall@5 when every `evidence` string appears
in the top-5 retrieved chunks (the corpus is only 11 chunks, so Recall@5 is an easy bar).

Run (Opik self-hosted from github.com/comet-ml/opik, `./opik.sh`; Ollama running):

    python eval/stub_backend.py &            # deterministic backend for tool cases, :5099
    OPIK_URL_OVERRIDE=http://localhost:5173/api OLLAMA_API_BASE=http://localhost:11434 \
      python eval/run_eval.py --name my-run [--judge ollama/llama3.2:1b] [--limit N]

Needs `pip install opik` (use a separate venv; litellm pins tokenizers differently from this project).

Current results: see `results/COMPARISON.txt` (before-fixes vs after-fixes, Gemini judge).
The first baseline (1B judge, polluted index) was removed as invalid.

Caveat: Hallucination / Answer Relevance / Context Precision / Context Recall are LLM-judge scores.
The baseline used a 1B local judge, which is weak (it scored unanswerable questions the model
answered anyway as low-hallucination). Treat judge numbers as indicative until calibrated against
hand labels. Opik's Hallucination is 0 = none, 1 = hallucinated.
`bench_latency.py` measures p50 and a per-stage breakdown over 10 requests.

Step 2 scripts (no Opik/judge): `bench_ttft.py` (TTFT p50/p95, rest vs stream), `run_multiturn.py` (10 LLM-drafted
conversations in `multiturn.jsonl`, scored by expected substrings), `bench_tokens.py` (prompt tokens, full vs rolling).
Set `LLM_TEMPERATURE=0` for reproducible runs.
