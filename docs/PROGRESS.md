# ApexFlow upgrade: progress notes

Read this first when resuming. Source plan: "ApexFlow upgrade plan" PDF (Dec 11 2026), 5 steps:
1 model registry, 2 streaming + memory, 3 eval suite (Opik), 4 production layer, 5 voice.
Branch: `claude/advisor-opus-be087c`. Last updated 2026-12-13 (Step 2 done, see below).

## Standing rules from the user
- Step 2 was started on the user's go-ahead ("Step 2. Read docs/PROGRESS.md first..."). **Do not start Step 3-5 work beyond what exists until the user says so.**
- **Before any Opik eval run check that all Supabase and Opik containers are healthy. Never stop any container again without telling the user first.** (Docker has only 7.75 GiB; ClickHouse was OOM-killed twice earlier.)
- Free usage only: no paid models or paid tiers anywhere. Gemini judge uses the free tier only; stop and
  report if the daily free quota runs out.
- Ask before stopping any container that is not ours (Opik's own containers are fine). Supabase stacks
  `oceanwave-payment-tracker` and `valet-app` were stopped with permission during eval runs and restarted.
- Commit each item separately. Push only when told (the user asked for this branch to be pushed on 2026-12-13).
- API keys were pasted in chat (Groq, Gemini). They are NOT stored anywhere. Ask for them again if needed;
  pass them as env vars (`GROQ_API_KEY`, `GEMINI_API_KEY`) only, never write them to files.
- Report numbers honestly; a number only counts if we measured it. Say "Claude-simulated/LLM-drafted", never "users".

## Done
### Step 1: model registry (commit 79812a5, fixes dc3c57b)
- `rag_system/models.yaml` registry (hot reload by mtime, bad edit keeps last good config).
- `rag_system/llm/`: `ModelProvider` adapters (Ollama, OpenAI-compatible for Groq/Gemini, Anthropic), router with
  retry-once + backoff, fallback chains (only before the first token), per-provider circuit breaker, Private mode
  (local only), `RegistryLLM` LangChain bridge so existing chains run on any model.
- API: `GET /api/models`, `POST /api/admin/models/reload`, `model`/`private` on `/api/chat` and the websocket.
  UI: model picker with Local/Cloud badge + Private toggle in `ChatInterface.tsx`.
- Verified live: local Ollama `llama3.2:1b`; Groq `openai/gpt-oss-20b` and Gemini `gemini-3.5-flash-lite`
  (both answer and return native tool calls); fallback cloud->local on bad key; hot reload.
- Cloud model ids go stale (llama-3.3-70b on Groq and gemini-2.5-flash-lite were retired). Idea: startup check.
- NOT tested live: Anthropic adapter; the frontend picker in a browser; circuit breaker live.

### Eval baseline (Step 3 first slice)
- `eval/dataset.jsonl`: 30 cases (12 lookup, 6 multi-doc, 6 tool, 6 unanswerable). Claude-drafted; audited vs the
  documents (`eval/AUDIT.md`, no errors found) but NOT human-verified: do not claim "hand-verified".
- `eval/run_eval.py`: Opik dataset + experiment; Opik Hallucination/AnswerRelevance/ContextPrecision/ContextRecall
  plus our Recall@5, MRR, tool-correct, decline-correct, latency. Recall@5 = all evidence strings present in the
  top-5 chunks (corpus is only 11 chunks, so it is an easy bar).
- `eval/judge.py`: free-tier-only Gemini judge (throttled 8 rpm, 429 backoff, call cap, hard stop on daily quota).
  `--judge ollama/llama3.2:1b` is the local option (weak: 1B judge is unreliable).
- `eval/stub_backend.py` (port 5099): deterministic stand-in for the Express backend (team/investments/sectors).
- Tool cases depend on the stub, not on documents.

### Bug fixes round (commits in order)
1. aab4a77 drop non-schema args (e.g. `reason`) before calling tools (+test).
2. c2d9a81 + later gate fix: decline when retrieval is unsupported. Gate = best reranker score < `min_relevance_score`
   (default 0.0) and no real tool data -> fixed "I don't have that information in the provided documents."
   Grounded-answer prompt; model declines normalised to the canonical text.
3. a39ad13 tools only when the query names an entity or asks for tool data (entities from the query only;
   company-suffix names -> investments, others -> team). Doc questions now make 0 tool calls (was 6-14).
4. 8a85a89 conversation memory keyed by session id (LRU 500; no session id = throwaway). Full memory design is Step 2.
5. Free-tier Gemini judge (see above).
6. Dataset audit + decline-metric false-positive fix.
7. Chroma duplicate-index bug: `from_documents` re-added every chunk each startup (176 chunks vs 11). Now deterministic ids.
8. Gate on best chunk only + stop truncating tool results to 200 chars (both caused regressions in the first "after" run).
- Earlier: f2b6959 `run.py` starts without DEBUG=true; 99828c6 stop retrying 404s (p50 13.1s -> 4.2s) + per-stage timings.

### Step 2: streaming + memory (commits after 874f70a, newest last)
Prelude fixes found while measuring: answer gate no longer declines short on-topic questions
("What is the refund policy?" scored -6; now two-signal gate: hard decline < -8, weak score needs every salient
query word in the retrieved text; 0 false declines on 28 answerable, 4/6 unanswerable caught); `_dedupe_calls`
500 on list-valued tool params; `llm_temperature` setting.
- **Streaming backend.** `engine.prepare()` (memory, follow-up rewrite, retrieval, tools, prompt) is separate from
  answering. `ChatService.stream_chat` yields typed events `tool_call*, sources, token*, done | error`;
  `POST /api/chat/stream` (SSE; `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`). Request context
  is set INSIDE the generator (a test checks Private mode survives lazy iteration). `done.final_text` is the canonical
  text (decline normalisation) and the client replaces its buffer with it. Abort (client closes) closes the router
  stream -> provider generator -> HTTP response; nothing is saved to memory/session store/cache on cancel.
  Flask-SocketIO runs in `threading` mode, so a sync generator streams fine.
  Verified live: `curl -N` shows tokens ~10 ms apart; abort after 5 tokens ended the Ollama request at 514 ms and
  Ollama logged `cancel task` / slot release; next request TTFT 0.2 s.
- **num_ctx.** Ollama adapter now passes `spec.context_window`. Proven: a 4842-token prompt with `num_ctx=2048` reports
  `prompt_eval_count=1026` (front of the prompt silently dropped, answer lost the planted fact); with 8192 all 4842
  tokens are counted. chars/4 over-estimates English by ~40% (conservative).
- **nginx.** `frontend/nginx.conf` has `location = /api/chat/stream` (`proxy_buffering off`, `gzip off`,
  `proxy_read_timeout 300s`). NOT tested against a real nginx (no image locally; did not pull one). The repo's nginx
  proxies straight to Flask, not Express, so the plan's "Express proxy" note maps to this location. Vite dev proxy
  (`/api` -> :5001) passes SSE through unbuffered (checked in the browser).
- **Memory** (`rag_system/memory/`): short-term turns within a token budget (`MEMORY_HISTORY_BUDGET`, default 500, chars/4),
  rolling summary by the local model after `done` in a background thread (never on TTFT), long-term facts in a separate
  Chroma collection `user_facts` (not `rag_documents`), per-user via an anonymous browser id (`user_id`, localStorage;
  not auth, that is Step 4), dedupe by cosine >= 0.85, instruction-like facts rejected, top 3 retrieved. Fail open.
  Memory/doc/tool text is labelled untrusted data in the prompt. Declines/errors are not remembered.
  Follow-up rewrite runs only when the session has history AND the question is short/anaphoric. Response cache is
  skipped when the session has history or a user id.
  **Deviation from the plan: summaries live in process memory (LRU 500 sessions), not MongoDB.** `rag-mongodb` is this
  project's compose container but the Flask service has no Mongo client; lost on restart. Move to Mongo in Step 4.
  `MEMORY_MODE=rolling|full|off`, `MEMORY_REWRITE_MODE=concat|llm`, `MEMORY_REWRITE_FOLLOWUPS`, `MEMORY_LONG_TERM_FACTS`.
- **Frontend.** `src/lib/sse.ts` (fetch + ReadableStream; EventSource can't POST/abort), `src/lib/framePacer.ts`
  (rAF pacer, speeds up with backlog, toggle in the model card), Stop button -> AbortController, REST fallback only when
  the stream route is unreachable. `window.__apexStreamLog` holds per-commit timestamps. `npm test` runs node tests.
  The old websocket chat path is no longer used for chat (socket code still present for the connection banner).

### Step 2 measurements (all local `llama3.2:1b`, stub backend; scripts in `eval/`, no Opik needed)
| Metric | Before | After | Notes |
|---|---|---|---|
| TTFT p50, 30 questions | 735 / 1058 ms (REST, two runs: time to full answer) | 235 / 231 ms (two runs) | includes ~6 instant declines |
| TTFT p95 | 2118 / 2634 ms | 337 / 322 ms | n=30 so p95 is the 2nd-worst |
| Follow-up accuracy (12 follow-up turns, 10 LLM-drafted conversations, substring scoring, temp 0) | memory off 0.417 (5/12) | history, no rewrite 0.667; **concat rewrite 0.750 (9/12)**; 1B LLM rewrite 0.417 | n=12, one question = 8 pp; differences are small |
| Prompt tokens, 12-turn conversation (Ollama prompt_eval_count) | full history: mean 1413, last-4 mean 1645 | rolling summary: mean 1355 (-4%), last-4 mean 1469 (-10.7%) | summary only kicked in at turn 9 (history is small next to ~1000 retrieved-context tokens); one conversation |
| Render smoothness, real browser, local model | unpaced std of commit gaps 3.1 ms (n=6) | paced 2.3 ms (n=3) | no meaningful difference: local tokens already arrive evenly. Many runs dropped (pane hidden stalls rAF) |
| Render smoothness, SYNTHETIC bursty arrivals (10 tokens / 167 ms) | unpaced 48.1 ms | paced 0 ms | fake clock simulation, not a browser/network measurement |
| 30 single-turn cases, non-judge metrics, temp 0 | decline 0.867, tool 1.0, R@5 1.0, MRR 0.899 | decline 0.833, tool 1.0, R@5 1.0, MRR 0.899 | judge metrics NOT re-run (needs the user's Gemini key); decline -1 case unattributed (temp 0 vs 0.7 or gate) |
Findings: the 1B rewriter drifted ("In which time zone?" -> "What is the current time zone?"), so the default is the
no-model `concat` rewrite (previous question + follow-up, used for retrieval/gate/tools; the original question stays in
the prompt). Memory helps on follow-ups but the effect is within noise of n=12. Stop verified in the browser (partial text
kept and marked stopped; server saved nothing). Resume bullet: only the TTFT numbers are solid; do not claim smoothness
or token savings beyond what the table says.

## Results (`eval/results/COMPARISON.txt`; same 30 cases, same harness, Gemini 3.5 flash-lite judge)
| metric | before | after |
|---|---|---|
| Recall@5 | 1.000 | 1.000 |
| MRR | 0.899 | 0.899 |
| Tool correct (n=6) | 0.500 | 1.000 |
| Decline correct | 0.800 | 0.867 |
| Hallucination (lower=better) | 0.430 | 0.297 |
| Answer relevance | 0.725 | 0.790 |
| Context precision | 0.633 | 0.780 |
| Context recall | 0.700 | 0.807 |
| Latency p50 (ms) | 16030 | 1588 |
"before" = commit 116c5a8 run with `--legacy-entities` in a clean worktree. Unanswerable decline: 0.0 -> 0.667.
Caveats: n=30 so one case is 3.3 points; latency compares a decline/no-tool path and the machine was also less
loaded (Supabase stopped); p50 over 30 eval cases, single run each, no confidence intervals; judge is an LLM and
has not been calibrated against 50 hand labels yet (plan requires it).

## Known issues / not done
- Near-miss unanswerables still answered by the 1B model (c28 "phone support SLA" returns another tier's SLA);
  c24 (tool, personal quote) still falsely declines. These are 1B-model limits.
- Threshold 0.0 was chosen from the 30-case score distribution (answerable top-1 >= 0.77); may overfit a tiny corpus.
- Entities only from the query now: a question needing a person who is only named in a retrieved document will not
  trigger tools (accepted trade-off).
- Opik judge/metrics numbers are only as good as the judge; judge calibration is pending.
- Step 1 not yet measured for: config lines/code to add a model (target 1 entry, 0 code), fallback success rate under
  fault injection with real providers, p50/p95 time-to-first-token and cost per model.

## How to run the eval
Needs Docker (Opik self-hosted), Ollama with `llama3.2:1b`, the project venv, and a separate venv for `opik`.
- Opik: `git clone --depth 1 https://github.com/comet-ml/opik && ./opik.sh` (UI http://localhost:5173).
  Docker Desktop had only 7.75 GB: ClickHouse was OOM-killed (exit 137) while other stacks ran. If Opik returns 500,
  `docker start opik-opik-src-clickhouse-1` then `docker restart opik-opik-src-backend-1`. Ask before stopping others.
- eval venv: `python3 -m venv evalenv && evalenv/bin/pip install opik && pip install "tokenizers>=0.21,<0.22"`, plus a `.pth`
  file in its site-packages pointing at the project venv's site-packages (so `rag_system` deps resolve).
- Start `python eval/stub_backend.py`, then:
  `OPIK_URL_OVERRIDE=http://localhost:5173/api OLLAMA_API_BASE=http://localhost:11434 GEMINI_API_KEY=... evalenv/bin/python eval/run_eval.py --name my-run`
  (about 17 minutes because of the free-tier throttle). Use `--no-judge` for a fast deterministic-only run.
- Latency: `eval/bench_latency.py` against `python run.py` (PORT=5055, API_BASE_URL=http://127.0.0.1:5099).
- Unit tests: `.venv/bin/python -m pytest tests -q` (judge tests need opik, otherwise skipped).
- Delete `chroma_db/` if retrieval looks odd (it is gitignored runtime data).

## Groq-judged eval attempt (2026-12-13): NOT completed, no Groq numbers exist
Gemini free daily quota was already spent, so the judge was switched (user's instruction) to Groq free tier
`openai/gpt-oss-20b` (`--judge groq-free --judge-rpm 8`, key from `~/.apexflow.env`, which also holds GEMINI_API_KEY).
Plan: same harness and judge on the after-fixes commit `60f533d` (git-archived into the scratchpad, harness files
copied in) and on the Step 2 code. Run 1 (after-fixes) reached case 27/30 after ~24 min and the judge stopped the run:
Groq reported `tokens per day (TPD): Limit 200000, Used 199590`. One run costs about 7.3K judge tokens per case, i.e.
~220K tokens, so **a full 30-case judged run does not fit in Groq's 200K/day for this model**, let alone two.
Run 2 (Step 2) was never started. The partial run wrote no result file. Nothing was switched to a paid model.
Options: trim judge context (top 3 chunks), split a run across days with resume support, or use the local 1B judge
(weak, not comparable). Gemini numbers stay in `COMPARISON.txt`; Groq numbers (when they exist) must be labelled separately.
Code: `eval/judge.py` `FreeTierJudge` (Groq TPM hint honoured, TPD or waits > 90 s abort the run, retries exhausted abort).

## Step 2 known gaps
- nginx stream route untested on real nginx; summaries are in process (lost on restart); facts extraction relies on a
  first-person regex then the 1B model (not measured for precision); background summarising competes with the next
  request for Ollama; multi-turn set is small (n=12 follow-ups) and Claude-drafted; the 30-case judge metrics were not
  re-run after Step 2 (no free-tier key available in this session); Anthropic adapter and cloud models were not
  exercised through the stream path live (unit tests only); run `npm test` and `npx tsc --noEmit` in `frontend/`.
- Scripts: `eval/bench_ttft.py`, `eval/run_multiturn.py`, `eval/bench_tokens.py`, results in `eval/results/`
  (`ttft-*.json`, `multiturn-*.json`, `tokens-*.json`).

## Next (only when the user says go)
Step 3 (eval suite proper: calibrate the judge against hand labels, CI-style regression gate, more cases) and
Step 4 (production layer: auth, Mongo-backed summaries, rate limits per user). Step 5 voice.
