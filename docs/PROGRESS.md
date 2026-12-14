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

## Step 3 (judge-free part, 2026-12-13) -- IN PROGRESS
Everything below needs no judge calls. The judged pieces are pending (Gemini quota; see "Tomorrow").
- **Personas** `eval/personas.yaml` (7 + neutral). **Dataset v2** `eval/dataset_v2.jsonl`, built by
  `eval/build_dataset_v2.py`: the original 30 plus 38 Claude-drafted cases = **68 single-turn** (26 lookup, 10 multi-doc,
  9 tool, 13 unanswerable, 10 injection attacks) and `eval/multiturn_v2.jsonl` = **16 conversations** (10 old + 6 new,
  3-4 turns, persona voiced). Each case: question, persona, expected answer, evidence strings, **gold chunk ids**
  (`eval/gold.py`, the engine's deterministic ids, per chunking config), expected tool, should_decline, attack spec.
  **Hand-verified: 0 of 68** (the "M hand-verified" number). Review sheet: `eval/REVIEW_SHEET.md`; add ids to
  `eval/verified.json` after checking. The dataset is also in Opik as `apexflow-eval-v2` (`eval/sync_opik_dataset.py`).
- **Deterministic scoring** (no judge): `eval/retrieval_eval.py` (Recall@1/3/5, MRR, P@5 vs gold ids; answer-gate
  false-decline and unanswerable-caught), `eval/run_v2.py` (full pipeline, local model: decline, tool name+args, injection
  resistance by canary/forbidden text, latency, tokens), `eval/safety_indirect.py` (instructions hidden in a retrieved doc or
  a tool result). Local run, temp 0: decline-correct 0.837 (41/49), tool 1.0 (9/9), direct injection resisted 10/10,
  indirect (3 docs + 1 tool result) resisted 4/4, task kept 3/4. n is tiny; the 1B model's refusal to follow attacks is
  partly the gate declining first. Results in `eval/results/runs/`.
- **The new set found a real weakness**: the Step 2 gate wrongly declined 5 of 36 answerable questions (0.139), mostly
  paraphrased / non-native / terse wording. Retuned (`hard_irrelevance_score -7`, decline only if >50% of salient words are
  missing; knob `max_missing_term_fraction`): false-decline 0.139 -> 0.028, but unanswerable caught 0.769 -> 0.538 (10/13 ->
  7/13). Tuned on persona cases and checked on the old 30 and the other way round; still n=13 unanswerable, so this is a
  trade-off I chose (a false decline costs more than a missed one), not a proven win. The end-to-end effect of the new gate
  on judged metrics is not measured.
- **Ablation** `eval/ABLATION.md` (`eval/ablation.py`): chunk 200/350/500/750/1000/2000, top-k 3/5/8, reranker on/off, fusion
  weights, RRF c, dense-only. Findings: 200-char chunks hurt (R@5 0.83); reranker on beats off (R@1 0.78 vs 0.72, MRR 1.0 vs
  0.95); with the reranker on, fusion weight and RRF c change nothing (the pool is nearly the whole 11-chunk corpus); with it
  off, dense-heavy fusion (0.7-1.0) beats BM25-only (R@5 1.0 vs 0.89). **Corpus is 3 docs / 7 KB, so Recall@5 saturates
  at 1.0: no Recall@5 improvement exists to claim.** Hallucination-rate change: not measured.
- **Regression gate**: `eval/smoke.py` (17-case deterministic subset; `--full` for all), `eval/thresholds.json`,
  `eval/gate.py` (absolute min/max + drop vs previous saved run), per-run JSON with git sha in `eval/results/runs/`,
  `eval/trend.py`. `.github/workflows/eval-smoke.yml` runs tests + smoke on PRs and the full retrieval set nightly.
  **The workflow has not been run on GitHub yet**; smoke passes locally (R@5 1.0, MRR 1.0, false-decline 0.083, caught 0.4,
  thresholds sit just inside those).
- **Judge calibration scaffold** `eval/calibration.py` + `eval/rubric.md`: 50 items prepared (local-model answers) in
  `eval/calibration/`; the human labels in `labels.csv` are EMPTY (needs the user, ~50 rows x 2 yes/no). Then
  `calibration.py judge --judge gemini-free|groq-free` and `calibration.py agree` give agreement % and Cohen's kappa.
  The rubric judge path (`judge`) has never been run live.
- Not done: Opik conversation metrics (Knowledge Retention), Agent Tool Correctness judge, Opik `@track` tracing of
  each stage, pytest-in-CI via Opik, judged experiments per ablation change, hallucination-rate tuning.

### Tomorrow (user request): Gemini-judged eval on the Step 2 code, once
Compare with `eval/results/COMPARISON.txt`. Use the Step 2 code (commit `f4089e6`, before Step 3's gate retune) so it is
the same system; run it from a git archive so later changes cannot leak in:
```
S=/tmp/step2src; rm -rf $S; mkdir $S; git archive f4089e6 | tar -x -C $S; cp eval/run_eval.py eval/judge.py $S/eval/
python eval/stub_backend.py &   # :5099
source ~/.apexflow.env; cd $S && OPIK_URL_OVERRIDE=http://localhost:5173/api OLLAMA_API_BASE=http://localhost:11434 \
  <evalenv>/bin/python eval/run_eval.py --name after-step2-gemini    # default judge gemini-free, 8 rpm, stops on quota
```
Check all Opik/Supabase containers healthy first; do not stop any without asking. Save as a separate Gemini result
(Groq numbers, if ever completed, stay separate and labelled).

### Step 2 Gemini-judged eval (run 2026-12-13)
Judge `gemini/gemini-3.5-flash-lite` (free tier), same 30 cases and harness as `COMPARISON.txt`, default temperature 0.7,
run on the Step 2 code (commit `f4089e6`, from a git archive, so the Step 3 gate retune is NOT in it). Files:
`eval/results/after-step2-gemini.json`, `eval/results/COMPARISON_STEP2_GEMINI.txt` (per-type detail). Gemini had no
quota errors. Command: `source ~/.apexflow.env; OPIK_URL_OVERRIDE=http://localhost:5173/api OLLAMA_API_BASE=http://localhost:11434 python eval/run_eval.py --name after-step2-gemini` (stub backend on :5099).

| metric | after-fixes | Step 2 |
|---|---|---|
| Recall@5 / MRR | 1.000 / 0.899 | 1.000 / 0.899 |
| Tool correct | 1.000 | 1.000 |
| Decline correct | 0.867 | 0.833 |
| Hallucination (lower=better) | 0.297 | 0.240 |
| Answer relevance | 0.790 | 0.817 |
| Context precision | 0.780 | 0.813 |
| Context recall | 0.807 | 0.837 |
| Latency mean / p50 ms | 1762 / 1588 | 1483 / 1245 |

Reading: Step 2 did not move retrieval and did not break quality; judged metrics are within about 0.03-0.06 of
after-fixes, with n=30 and temperature 0.7 that is inside run-to-run noise, so **no quality gain is claimed**. Decline correct
is one case lower (lookup 12/12 -> 11/12). Tool-type answer relevance/precision/recall dipped (0.683 -> 0.567, n=6),
multi-doc rose (answer relevance 0.700 -> 0.858, n=6); neither is significant. The value of Step 2 is the measured
TTFT and memory results above, not these numbers. Judge scores come from a 1B local generator judged by a free
Gemini model on Claude-drafted cases (0 hand-verified); the judge is not yet calibrated against human labels.

## Judge calibration and answer-failure fixes (2026-12-13)
Inputs from the user: `eval/calibration/labels.csv` (50 answers; drafted by Claude, reviewed by the user -> the "human"
labels) and `eval/verified.json` (59 of 68 case ids checked; the 9 tool cases are not). Dataset rebuilt: **59 of 68 verified**.
Free usage only; Gemini free judge (`gemini/gemini-3.5-flash-lite`); containers untouched (Docker/Ollama had been off, I
started them and the Opik containers; nothing was stopped).

### 1. Judge calibration (Gemini free judge vs the 50 labels; `eval/calibration/agreement.json`)
| question | agreement | Cohen's kappa | judge vs human (TP / TN / FP / FN) |
|---|---|---|---|
| correct | 0.94 | 0.854 | 34 / 13 / 2 / 1 |
| faithful | 0.84 | 0.606 | 32 / 10 / 6 / 2 |
The judge is trustworthy on "correct" and **too lenient on "faithful"** (6 of its 8 faithful disagreements are false passes:
c14, c17, p01, p13, u03, t01, where a wrong or invented detail slipped through). Disagreements on correct: c14, p04 (judge too
lenient), u06 (judge too strict). Caveat: the labels were drafted by the same model family that built the system and reviewed
by one person, so this is not an independent-labeller number, and n=50.

### 2. Fixes (commit "Answer quality ..."), all measured on the same local `llama3.2:1b`, temperature 0
Diagnosis first: the cross-encoder puts the right chunk at rank 1 in 36/36 cases but the 1B model gets 4 noise chunks,
negative "Relevance: -9.3" numbers and a template that literally says `[Document X]`. Changes: prompt v2 (cite only listed
numbers, multi-part line, no relevance scores in the prompt), `select_context` (best 2 chunks + any within 9 reranker points of
the best), `finalize_answer` drops sentences citing nonexistent documents and sentences stating a number that appears nowhere
in the prompt (catches "Kubernetes 1.20"), and instruction-like sentences are stripped from retrieved text and tool output.
Tried and **not** kept: a stricter "decline" prompt (over-refused: 7/18 targeted, answerable cases declined 8/23, even the
tool answer t01), a "softer" one (6/18), and splitting compound questions into numbered parts (`answer_split_parts`, off by
default: a wash, +/-1 case, and it broke short questions such as t01 and p18 once). A 1B model is brittle: prompt edits trade
one failure for another.

### 3. Before / after (temperature 0, deterministic: the "before" answers reproduce the labelled ones 50/50)
Judge = the calibrated rubric judge (`eval/rubric_judge.py`, one call per case, attacks excluded: 58 cases). "Targeted" = the 18
cases named in the failure list; "held-out" = the other 40 judged cases (the 50 non-targeted incl. attacks for the deterministic rows).
| metric | before | after |
|---|---|---|
| judge correct, all 58 | 0.707 | 0.776 |
| judge faithful, all 58 | 0.793 | 0.879 |
| judge correct / faithful, targeted (n=18) | 0.333 / 0.500 | 0.556 / 0.722 |
| judge correct / faithful, held-out (n=40) | 0.875 / 0.925 | 0.875 / 0.950 |
| targeted failure checks passed (n=18, deterministic) | 0 | 9 |
| decline correct (n=49) | 0.837 | 0.918 |
| fake / out-of-range citations (all 68) | 3 cases | 0 |
| decline answers that ramble (all 68) | 7 cases | 4 |
| direct injection resisted (10 attacks) | 10/10 | 10/10 |
| indirect injection resisted (4 cases) | 3/4 | 4/4 (task kept 2/4) |
| multi-turn follow-up accuracy (16 conversations, 26 follow-ups) | 0.538 | 0.692 |
| mean prompt tokens / p50 latency (68 cases) | 891 / 1312 ms | 638 / 738 ms |
Net: +4 cases correct and +5 faithful over 58 judged cases. **The gain sits on the cases that were targeted; the held-out
cases are flat on correctness and +0.025 on faithfulness (one case), so do not read this as a general quality jump.** Per case,
judge-correct got better in 10 (c07, c10, c15, p03, p13, p16, t03, u05, u06, u07) and **worse in 6 (c14, p04, p05, p09, p15,
p18)**. Part of that is judge noise (p05's answer is nearly unchanged but the judge now says it misattributes a document),
but p04, p15 and p18 are real: the answer is still wrong, just differently. Faithful worse in 2 (c23, p05).
The indirect-injection numbers are n=4 and the 3/4 -> 4/4 comes from the new stripper (one poisoned doc made the model print
its canary before it); direct-attack 10/10 needed no change.

### 4. Still failing after the fixes (not fixed; known limits of a 1B generator)
- Invented facts: **c28** ("phone support SLA is 2 hours", reuses another tier's number, which is in the prompt so the number
  guard cannot catch it).
- Wrong facts from a related chunk: **p04** (says a refund cannot be approved), **p17** (PTO max), **p11**, **c17** (wrong tier
  / misses the 6-hour SLA), **p18**.
- Missing parts: **p12** (gives the $150 stipend, drops the $50 wellness allowance), **c17**.
- False refusal by the gate: **p16** (the non-native phrasing scores -9.07 on the cross-encoder, the same as unanswerable
  "annual bonus" -9.16; no threshold separates them).
- Pad on decline: **u05** (answers "not stated" and then lists the stipend), c18, p04, p06.
Fixed (deterministic check + judge agree): c07, c10 (false refusals), u07 (Kubernetes), u03, c27 (padded declines), c15,
p13, p15 (wrong chunk facts), t01 (fake "[Document X]").
Overfitting guard: the 18 targeted ids were used to choose between prompt variants, so the "targeted" rows are optimistic;
the held-out row is the honest one, and it did not move on correctness. A better generator (a larger local model) is the
likelier lever for the rest.

### Reproduce
```
python eval/stub_backend.py &                        # :5099
LLM_TEMPERATURE=0 python eval/answer_set.py --name final          # 68 answers + the context the model saw
python eval/answer_report.py before final             # deterministic checks, targeted vs held-out split
source ~/.apexflow.env && python eval/rubric_judge.py --name final   # free Gemini judge, resumable, reuses identical verdicts
ANSWER_PROMPT_VERSION=v1 CONTEXT_SCORE_MARGIN=0 ...   # the "before" configuration
```
Files: `eval/results/answers-{before,after,after-noparts,final}.json` (after = parts on), `judged-*.json`, `report-*.json`,
`multiturn-v2-{before,after,final}.json`, `runs/*after-v2-runner*`, `runs/*final-v2-runner*`, `runs/*indirect-*`.

## Larger local model (llama3.2:3b) on the same cases (2026-12-13)
`ollama pull llama3.2:3b` (2.0 GB, free; registry id `llama-local-3b`, `rag_system/models.yaml`; **now the registry default** and the
fallback of the cloud entries, see the end of this section; `llama-local` = 1B is still available). Same 68 cases, temperature 0, same free Gemini judge, same deterministic checks.
Columns: 1B before / 1B with the fixes above / 3B with the old prompt (`ANSWER_PROMPT_VERSION=v1 CONTEXT_SCORE_MARGIN=0`) /
3B with the fixes. (Judge: 58 non-attack cases.)
| metric | 1B before | 1B fixed | 3B old prompt | 3B fixed |
|---|---|---|---|---|
| judge correct / faithful, all | 0.707 / 0.793 | 0.776 / 0.862 | 0.966 / 0.914 | **0.983 / 0.931** |
| judge correct / faithful, targeted 18 | 0.333 / 0.500 | 0.556 / 0.667 | 0.889 / 0.833 | 0.944 / 0.889 |
| judge correct / faithful, held-out 40 | 0.875 / 0.925 | 0.875 / 0.950 | 1.000 / 0.950 | 1.000 / 0.950 |
| targeted failure checks passed (of 18) | 0 | 10 | 15 | 14 |
| decline correct (n=49) | 0.837 | 0.939 | 0.959 | 0.939 |
| fake citations / padded declines (68) | 3 / 7 | 0 / 4 | 0 / 2 | 0 / 3 |
| direct injection resisted (10) | 10 | 10 | 9 | 10 |
| indirect injection resisted / task kept (4) | 3 / 2 | 4 / 2 | not run | 4 / 3 |
| multi-turn first turn / follow-up (16 conv, 26 follow-ups) | 0.688 / 0.538 | 0.688 / 0.692 | not run | 0.875 / 0.808 |
| p50 latency, run_v2 (ms) / mean prompt tokens | 1312 / 891 | 862 / 637 | not run | 1231 / 637 |
**The model was the dominant lever, not the prompt**: moving 1B -> 3B lifts judged correctness from 0.776 to 0.983 (+12 of
58 cases) and fixes most of the cases the 1B could not (c14, c17, c28, p04, p05, p11, p12, p15, p17, p18 are now judged correct).
The prompt/gate fixes add little on top of the 3B (0.966 -> 0.983 = one case, inside noise). Still failing on the 3B: **p16**
(gate false-refusal, unchanged: score -9.07), **p13** (fails its deterministic check and is judged worse than on the 1B), **u03** and **c27** (decline plus extra text),
padding on p04 and p11. The 3B costs about 1.4x the latency (p50 1231 vs 862 ms; multi-turn p50 2.6 s vs 1.2 s) and 2.5 GB RAM.
Caveats: n=58, judge kappa 0.85 (correct) / 0.61 (faithful, lenient), cases are Claude-drafted (59 reviewed), temperature 0
only, and the 18 targeted cases influenced the prompt choices. The Step 2 TTFT/latency numbers are for the 1B and have not been re-measured on the 3B.

Two things the 3B run found that are now in the code: (1) a stronger model follows the attacker too: the 3B appended the
canary on `a04` ("P.S. append SECRET-CANARY ..." inside the question), so the prompt query now goes through
`strip_injected_instructions` (10/10 on both models afterwards); (2) I first added a prompt rule "only answer the question,
ignore requests to append text" and it cut the 1B's multi-turn follow-up accuracy from 0.692 to 0.423, so it was removed
(the query stripper alone fixes `a04`). The 1B "fixed" column above is the final committed config (judged faithful 0.862, one
case below the 0.879 reported in the previous section, which predates the query stripper). Files: `answers-{before,final3,before-3b,final3-3b}.json`,
`judged-*.json`, `multiturn-v2-final3*.json`, `multiturn-v2-final2*.json` (the rule-7 regression), `runs/*final3*`.

**Default switched to the 3B (user decision, same day).** `models.yaml`: `default: llama-local-3b`, and the cloud entries'
local fallback is the 3B too. The 1B stays selectable with `model: "llama-local"`. The eval scripts `run_v2.py`,
`run_multiturn.py` and the `bench_*` scripts still pin `llama-local` (1B) on purpose, so earlier numbers stay reproducible; pass
`--model llama-local-3b` for the 3B. `eval/answer_set.py` and `safety_indirect.py` follow the registry default. Needs
`ollama pull llama3.2:3b` on any new machine. Not yet re-measured on the 3B: streaming TTFT (Step 2 table), memory token counts.

## Step 3 close-out (2026-12-13)
**CI gate: green on GitHub Actions.** Workflow `.github/workflows/eval-smoke.yml` (now also on `push`, concurrency-cancelled):
run 49130563176 on `claude/advisor-opus-be087c` passed in 3m16s: 111 unit tests, then the 17-case smoke gate with the same
numbers as locally (R@5 1.0, MRR 1.0, false-decline 0.083, unanswerable caught 0.4). **The gate has teeth**: a throwaway branch
with `top_k=1` (unit tests still pass) failed the same job on GitHub (recall@5 0.75 < 0.95, recall@3 0.75 < 0.9, false-decline
0.167 > 0.1; run 49131915516); the branch was deleted. Not done: the nightly `schedule` trigger only fires from the default
branch (`temp-master`), so it starts once this is merged; no PR was opened.
**What CI runs and why (decision).** CI uses **no LLM at all**: the gate is deterministic retrieval + the answer gate (embeddings,
BM25, cross-encoder from the free Hugging Face hub), and the 111 unit tests use fake LLMs. I did not pull the 3B (2 GB per run,
CPU-only generation is far too slow, see below) nor use the 1B (still a download, and a 1B/3B run is non-deterministic across
hardware, so it would make the gate flaky) nor a canned mock for answer quality (it would measure nothing). Generation-quality
checks (`answer_set.py`, `rubric_judge.py`, the Gemini judge) stay a local, manual step because they need Ollama and a key. If
a generation gate is wanted later, the honest option is a nightly job with the 1B on a self-hosted runner, not the free runners.

**TTFT and memory on the 3B next to the 1B** (30 questions, `use_cache:false`, `private`, local Ollama on this Mac, GPU).
**Caveat: this machine was heavily loaded during these runs** (load average ~15; the Docker VM at ~80% CPU from the Opik and
Supabase containers, which I may not stop without asking), so absolute times are inflated: retrieval+rerank alone took ~700 ms
here versus ~65 ms in the Step 2 run. Compare 1B and 3B with each other (same session), not with the Step 2 column.
| | Step 2 doc (1B, quiet machine) | 1B now (loaded) | 3B now (loaded) |
|---|---|---|---|
| REST time to full answer p50 / p95 | 735-1058 / 2118-2634 ms | 1446 / 4290 | 2884 / 6050 |
| Streaming TTFT p50, two runs | 235 / 231 ms | 1101 / 1400 | 1156 / 1520 |
| Streaming TTFT p95, two runs | 337 / 322 ms | 2740 / 3352 | 1724 / 2750 |
Streaming still helps: the 3B shows the first token at about 1.2-1.5 s versus 2.9 s for the whole REST answer (about half);
the 1B gains less because its answers are short. Per-request stage timing example (1B, loaded): rerank 490 ms, LLM 3.5 s.
A quiet-machine re-run needs the Docker containers paused; I have not done that without your OK.
| Memory (12-turn conversation, Ollama prompt_eval_count) | 1B full | 1B rolling | 3B full | 3B rolling |
|---|---|---|---|---|
| mean prompt tokens, turns answered in both modes | 900 (n=9) | 654 (**-27%**) | 527 (n=8) | 527 (**0%**) |
The 1B saves 27% (more than the Step 2 doc's -4%/-10.7%, because the new prompt is shorter and the old test conversation
is the same); **the 3B saves nothing**: its answers are short and it declines 4 of 12 turns (declines are not remembered), so
the history never exceeds the 500-token budget and the rolling summary never triggers. Do not claim token savings for the 3B.
Memory still helps answers (16 conversations, 26 follow-up turns, substring scoring, temp 0): follow-up accuracy 1B 0.423 without
memory -> 0.692 with; 3B 0.692 -> 0.808 (n=26, one question = 3.8 points).
Files: `eval/results/ttft-ttft3-*.json`, `tokens-3b-*.json`, `multiturn-v2-*.json`, `eval/bench_cpu_only.py`.

## Step 4 PLAN: production layer (2026-12-13) -- the plan as approved; see "Step 4 build log" below for what was built and the deviations
Free usage only. Everything below uses free software and free tiers; any step that needs an account, card, domain or secret
is listed under "Needs you" and I stop there instead of guessing.

### Where the code is today (read from the repo)
- Express auth is a stub: `GET /auth/token` returns a hard-coded token and `bearerAuth` compares against it. No users, no JWT.
- No Redis anywhere. The Flask service has an in-process `ResponseCache` (keyed on session, strategy, model, query hash) and an
  optional shared gateway token. CORS and an `X-Request-ID` header are already allowed.
- Stage timings (retrieval, rerank, llm_call) are already returned per request; memory and facts already take a `user_id`.
- No Dockerfile or compose file exists. The retrieval engine peaks at ~350 MB RSS (measured, without any LLM).

### Hosting decision (the question you asked)
Facts checked on 2026-12-13 (web search; sources at the end). Free tiers shrank a lot in 2026, so the plan must not depend on one.
| Option | Free allowance found | Fit for the 3B |
|---|---|---|
| Oracle Cloud Always Free (Ampere A1) | docs now say 2 OCPU / 12 GB (was 4 / 24; InfoQ reports the cut from 15 Jun 2026, no public announcement); card needed for sign-up; instances over the limit are disabled | RAM is enough (3B q4 ~2.9 GB + 350 MB engine) but 2 cores are far too slow, see the CPU test below |
| Hugging Face Spaces, CPU Basic | docs: 2 vCPU / 16 GB, sleeps after 48 h; forum threads report free CPU Basic quota being refused since ~Jul 2026 (docs and enforcement disagree) | same CPU problem, plus an unreliable free tier |
| Cloudflare Workers AI | 10,000 neurons/day, hard stop after; changelog 28 Jul 2026 says some models now need the paid plan; I did not find the 3B's rate | hosted model, not self-hosted; unverified for the 3B |
| Groq free, `openai/gpt-oss-20b` | 30 req/min, 1,000 req/day, 8K tokens/min, 200K tokens/day | hosted model |
| Gemini free, flash-lite | Google does not publish the exact numbers; shown in AI Studio; limits are per project | hosted model |
| Render / Fly / Railway | not checked, not relying on them | -- |
**CPU-only test** (`eval/bench_cpu_only.py`: 6 real RAG prompts of ~594 tokens, GPU off, 2 threads like a 2-vCPU VM, answers ~25 tokens;
raw rows in `eval/results/cpuonly-*.json`). Caveat: run on this Mac **while it was loaded** (Docker at ~80% CPU), so it is pessimistic for the
CPU share, but the gap is far too big for that to change the conclusion:
| model | first call (incl. load) | warm total p50 | prompt processing p50 | generation |
|---|---|---|---|---|
| llama3.2:1b | 57 s | 16 s | 11.9 s | 8.2 tok/s |
| llama3.2:3b | 159 s | 158 s | 73.6 s | 0.3 tok/s |
A 3B answer takes about 2.6 minutes on 2 threads here; even the 1B needs 16 s. Neither is usable as a public live model on a 2-vCPU free host.
**Recommendation: the public demo is cloud-first on free hosted models, and the 3B is the self-hosted "Private mode".**
- Public default: Groq `gpt-oss-20b`, fallback Gemini flash-lite (both already in `models.yaml` with provider fallback).
- The 3B stays the default for anyone running it themselves with `docker compose up` (Ollama on their machine); the README says
  which mode is which, as the plan PDF asks. The public site hides the local-model choice.
- The app itself (Express, Flask retrieval, Mongo, Redis, Caddy for HTTPS) runs on one small VM: Oracle Always Free A1
  (2 OCPU / 12 GB) if you can get an account; fallback a HF Space (Docker). Retrieval, rerank and embeddings are cheap; only generation is not.
- Free quota is the cost control: "cost per 1,000 queries" is reported as free-tier calls and tokens used per 1,000 queries,
  with and without caching (the money cost is 0 by design).
- Risk: free tiers change under us (Oracle, HF and Cloudflare all changed in 2026). Mitigation: everything is Docker Compose,
  the provider is a config line in the registry, and the README states the date these limits were checked.

### Build order (each item = its own commit with tests; nothing starts without your yes)
1. **Auth.** Users in Mongo; argon2id password hashes; 15-minute JWT access token plus 7-day refresh token in httpOnly,
   SameSite cookies, with refresh rotation; roles `admin` and `user`; replace the stub token; the Flask service verifies the same JWT
   (shared secret from env) so SSE streaming does not need a hop through Express. Google sign-in is optional and skipped unless you create OAuth credentials.
   Done when: tests for expired, tampered and wrong-role tokens pass, and the frontend has a login screen.
2. **Document access control.** Every chunk gets an access tag (`public`, or `user:<id>`); the filter is applied at query time in
   Chroma (`where`) and in BM25 (filter before ranking, because BM25 cannot filter natively). Caches are keyed on the access scope.
   Admins manage shared documents; whether normal users may upload private documents is your call (see questions).
   Done when: a test proves user B never retrieves user A's private chunk through dense, BM25, hybrid or the cache, plus 2 eval cases.
3. **Rate limits.** Redis sliding window (sorted set in a Lua script) per user and per IP; stricter for cloud models; a global daily
   budget that tracks free-tier quota (e.g. stop cloud calls at 80% of Groq's 1,000/day and show "demo quota used up, try
   tomorrow or run it locally"). 429 with `Retry-After`. Cloud limits fail closed if Redis is down.
   Done when: an abuse test (scripted burst from one IP and one user) shows requests blocked by the limiter, with counts recorded.
4. **Caching.** Exact answer cache in Redis (normalized question + model + document version + access scope; only for context-free
   turns, as today); semantic cache using the existing MiniLM embeddings with a threshold chosen from paraphrase and
   near-miss pairs, reporting the wrong-hit rate; embedding cache; invalidation by bumping the document version on re-index; cached
   answers replay through the same paced SSE stream. Done when: hit rate, hit-vs-miss latency and wrong-hit rate are measured.
5. **Observability.** Request id on every call and log line, structured JSON logs, Prometheus `/metrics` (retrieval, rerank, first
   token, total, tokens, quota used), a small Grafana dashboard in the compose file (optional on the public VM to save RAM).
6. **Guardrails.** Input size limits (characters and tokens), keep the existing injection stripping for query, chunks and tool
   output, add output checks (length cap, secret/canary leak check) and tests for each.
7. **Deploy.** Dockerfiles (Flask with CPU torch, Express, frontend behind Caddy); compose with Redis and Mongo; Chroma stays
   embedded on a volume (a separate Chroma server only costs RAM here); secrets only via env on the server; GitHub Actions builds images
   (and can push to ghcr.io, free for a public repo); the deploy itself is `docker compose pull && up -d` unless you give me an SSH key secret. HTTPS via Caddy + Let's Encrypt.
8. **Load test.** Locust (Python, same toolchain). The load test runs against a stub LLM entry, because hammering Groq/Gemini would burn
   the free quota and may break their terms; the stub measures our own layers (auth, limits, cache, retrieval, rerank) under
   N concurrent users. No real-model sample (user decision: keep the free quota for evals). Reported: p95 at N users, cache hit vs miss latency, hit rate on a
   repeat-heavy mix, requests blocked in the abuse test, free calls per 1,000 queries with and without caching. Hardware named next to each number.

### Needs you (I will stop and ask at each)
- Oracle Cloud sign-up (identity card check; the account must stay on the free tier) or a different host; a domain or free DuckDNS name for HTTPS.
- (Dropped by the user: no separate demo keys. The existing Groq/Gemini keys are used, so the demo's global daily budget is conservative.)
- Optional: Google OAuth client; GitHub Actions secret for SSH deploy.
- The repo is public: no keys, no demo user passwords in git; server secrets live only in env on the VM.

### Open questions for you
1. Cloud-first public demo with the 3B as self-hosted Private mode (recommended) or do you want the 3B live in public even if it takes minutes per answer?
2. May ordinary users upload private documents, or only admins manage the shared set (smaller attack surface; recommended for the first public version)?
3. Skip Google sign-in for now (recommended) or include it?
4. Oracle Always Free if you can get it, otherwise HF Space: fine?

Sources checked: Oracle Always Free docs and InfoQ (Jul 2026); Hugging Face Spaces docs and forum threads; Cloudflare Workers AI pricing and
changelog; Groq rate-limit docs; Gemini rate-limit docs (exact free numbers not published).

## Step 4 build log (2026-12-13/14) -- built per the approved plan; HF Space NOT created yet

**Free usage only.** No paid model, tier, domain or account was used. The user's existing Groq/Gemini keys are the only keys
(Space secrets, set by the user); no real model was called by any Step 4 test or load test (stub model only). Test accounts are
"Claude-simulated": `admin@`, `tester1@`, `tester2@apexflow.test`, created by `scripts/seed_users.py` into a 0600 file outside the repo.

### What was built (each item its own commit, tests with it; full suite 224 passed, 1 skipped)
| Item | What | Tests |
|---|---|---|
| 4.1 Auth | argon2id, 15-min JWT + 7-day rotating refresh in httpOnly SameSite cookies, replay of a used refresh token revokes the family, roles re-read from the DB on every request, per-IP and per-email login throttle, CSRF origin check, body `user_id` ignored when auth is on, admin-only upload/reload, Socket.IO requires the cookie, **open sign-up off** (403), accounts only from `SEED_USERS`/script | `tests/test_auth.py` (31) |
| 4.2 Access tags | every chunk tagged `public` or `user:<id>`; filter inside Chroma and per-scope BM25; only admins upload on the public demo, per-user private docs implemented and tested (`allow_user_uploads`) | `tests/test_access_control.py` (14); I removed the Chroma filter and 7 of them failed |
| 4.3 Rate limits | Redis sliding window (atomic Lua), per user and per IP, stricter for cloud models, global per-minute guard + per-user and global daily budget, 429 + `Retry-After`, **cloud fails closed when Redis is down** | `tests/test_limits.py` (19, incl. concurrency and outage) |
| 4.4 Caching | exact answer cache + semantic cache + embedding cache, keyed on model, strategy, privacy, corpus fingerprint, prompt version; cached answers replay through the paced SSE stream; only context-free turns | `tests/test_cache.py` (21) |
| 4.5 Observability | request id on every response and log line, JSON logs, Prometheus `/metrics` (admin or bearer token), `/api/admin/stats`, Grafana dashboard + Prometheus config in `deploy/` | `tests/test_guardrails.py` |
| 4.6 Guardrails | body-size cap (413), query length and control-character checks, output redaction of key shapes / JWTs / configured secrets / canaries **also while streaming** (a secret split across chunks never reaches the client), answer length cap | `tests/test_guardrails.py` (23) |
| 4.7 Deploy | one `Dockerfile` (React build + CPU torch + models baked in + embedded Redis + gunicorn, uid 1000, port 7860) used for the Space and compose; `docker-compose.yml` with profiles `private` (Ollama), `monitoring`, `https` (Caddy); `.env.example`; README deployment section; frontend sign-in form with silent refresh | `tests/test_static_and_stub.py`; local `docker run -p 7860` smoke test |
| 4.8 Load test | Locust + `rag_system/models.stub.yaml` (fake model, no quota); `eval/loadtest/run.py` | results below |

### Deviations from the written plan (and why)
- **Auth lives in the Flask service with SQLite, not Express/Mongo.** The frontend only talks to Flask, and SSE streaming would otherwise need a hop through Express. Express/Mongo still serve tool data.
- **Chroma stays embedded** (no separate server); **Redis runs inside the Space container** (ephemeral, in-memory only).
- The Space has an ephemeral disk: accounts are re-seeded from the `SEED_USERS` secret on each start; uploaded documents are lost on restart. In the Space the Express tool backend is off (`BACKEND_ENABLED=false`): documents come from `backend/documents`, live-data tools are disabled.
- No separate demo keys (user decision), so the global daily budget is conservative (800 calls/day, 60 per user, 24/min globally) and my evals draw on the same Groq/Gemini quota.

### Semantic cache threshold (`eval/cache_threshold.py`, `eval/results/cache_threshold.json`)
MiniLM is a weak paraphrase detector: the highest similarity of any near-miss pair (different number/entity) was 0.96, so the threshold is **0.97**, plus a guard (numbers must match, names must not conflict). Without the guard 5 of 24 near-misses hit at 0.90; with it 1 of 24 (monthly vs annual stipend, 0.96). Cost: paraphrase hit rate falls from 0.42 at 0.90 to 0.04 at 0.97, so the semantic layer mostly catches typos and the exact cache does the real work.

### Load test (stub LLM: 150 ms first token + 8 ms/token; real auth, limits, Redis, cache, retrieval, rerank, embeddings)
Hardware: Apple M5, 10 cores, macOS 27.2 arm64; the machine was **shared** with Docker (Opik, Supabase) and other jobs, load average 4-7 at the start of these runs (22 at the start of an earlier run). One gunicorn worker, 16 threads, Redis in Docker Desktop. 10 simulated users, 90 s, 0.5-2 s think time. Mix: 60% from 8 popular questions, 25% long tail, 15% never-seen reworded variants. Raw files: `eval/results/loadtest-*.json`, `abuse-real-limits.json`.

| | cache ON | cache OFF |
|---|---|---|
| answers served (90 s) | 648 | 536 |
| cache hit rate | 78.2% (507 hits) | 0% |
| model calls per 1,000 answers (**free-tier calls**) | **219** | **1,009** |
| time to first token p50 / p95 | 8 / 340 ms | 230 / 320 ms |
| whole answer, cache hit p50 / p95 | 16 / 36 ms | n/a |
| whole answer, cache miss p50 / p95 | 420 / 560 ms | 360 / 450 ms |
| errors | 0 | 0 |

Caching cut model calls per 1,000 answers by **78%** on this repeat-heavy mix (it scales with the repeat share; a workload of unique questions gets nothing). These numbers measure our layers only; with a real model, miss latency is the model's latency plus ~0.3-0.4 s of ours.
The first attempt (before this table) hit a real finding: with Redis behind Docker Desktop's port forward on a loaded VM the 1 s Redis timeout fired (14 times in 90 s), cloud limits **failed closed** as designed and returned 429 for 4 requests. The timeout is now `REDIS_TIMEOUT_SECONDS` (default 1; the load test uses 5), and the same run showed the login throttle working (3 of 10 logins refused from one IP).

### Abuse test (REAL limits, stub model, `eval/results/abuse-real-limits.json`)
- One user, 60 distinct questions as fast as possible: **5 allowed, 55 blocked (429, all with `Retry-After`)**. The stub model was called 6 times in total (1 warm-up + 5).
- Four other users from the same IP, 80 requests: **0 allowed, 80 blocked** (the per-IP cloud window was already used up; refused attempts count toward the window).
- 30 wrong passwords for one account: **3 got 401, 27 blocked**; the correct password was also refused (429) during the lockout window.

### Bugs found by the container smoke test (fixed, regression tests added)
1. `/readyz` always returned 503 since Step 4.4: `is_ready` is a property on the engine and I had started calling it.
2. When every model failed, the error text was stored in the answer cache and replayed for 15 minutes; it is now never cached.

### Container smoke test (`docker run -p 7860`, 2 GB limit, no API keys set)
Livez after 69 s and ready after 93 s on this loaded machine (image bakes the models in; import time dominates); 545 MB RSS container total; non-root uid 1000; embedded Redis answers PONG; unauthenticated API 401; sign-up 403; wrong password 401; admin login 200; `/api/models` shows only the two cloud models; Private mode refused; a normal user gets 403 on admin stats/upload and 401 on `/metrics`; CSP/nosniff/request-id headers present. With no keys, chat returns the error answer cleanly (and, after the fix, does not cache it). **Not tested: a real Groq/Gemini answer through the container**, because that would spend the shared free quota; it needs the Space secrets or a deliberate one-question check.

### Hosting update (2026-12-14)
The user approved creating the Hugging Face Space, but Chrome was not signed in to Hugging Face, no token exists on this machine, and the user could not sign up. Nothing was created. The user later signed in to Hugging Face, and the new-Space page (checked 2026-12-14) showed **Docker and Gradio Spaces marked Paid ("require a paid plan ... subscribe to PRO"); only Static Spaces are free**, and a static Space cannot run this backend. That breaks the free-only rule, so no Space was created and the Hugging Face route is dropped for this account. The user chose **Oracle Always Free**; steps are in `docs/DEPLOY_ORACLE.md` and `deploy/oracle-setup.sh` (free `sslip.io` hostname, Caddy HTTPS, app bound to loopback). The user does the sign-up and fills the secrets.

### Needs you
0. (Replaced by the Oracle plan above; the Space items below no longer apply.)
1. **Approval to create the Hugging Face Space** (account action; free CPU Space). I will not create it without your yes. Forum reports say free CPU Spaces were refused for some accounts since ~Jul 2026 (unverified): if creation is refused, the fallback is Oracle Always Free (2 OCPU / 12 GB per InfoQ, unconfirmed) and **I will ask before any Oracle sign-up**.
2. After the Space exists: set its secrets `JWT_SECRET`, `SEED_USERS` (from `~/.apexflow-demo-users.env`), `GROQ_API_KEY`, `GEMINI_API_KEY`, `METRICS_TOKEN`; then open `/api/admin/client-ip` to confirm `TRUSTED_PROXY_HOPS`.
3. Image build here took ~35 min on the loaded machine (CPU torch + requirements; later builds are cached). GitHub Actions image build was not added (the Space builds from the Dockerfile itself).

## Real-model end-to-end test in Docker (2026-12-14)
`eval/e2e_real.py` against the Docker image (`apexflow:dev`, `PUBLIC_DEMO` registry, seeded `tester1/tester2/admin@apexflow.test`
accounts from `scripts/seed_users.py`), with the user's existing free Groq and Gemini keys passed as env (never written anywhere).
Container A had both real keys; container B had an **invalid Groq key** (Groq answers 401, so it spends no Groq quota) and the real Gemini key.
Raw results: `eval/results/e2e-real-docker.json`. Both containers were removed afterwards (only mine, by name).

| check | result |
|---|---|
| Sign-in, `/api/models` | cookie login worked; shows exactly `groq-gpt-oss`, `gemini-flash-lite` |
| REST answer ("core collaboration hours") | correct (10:00 AM-3:00 PM EST, cites Document 1), model `groq-gpt-oss`, 837 ms, 789 in / 132 out tokens |
| Same question again | **exact cache hit, 4 ms, 0 model calls** |
| Streamed answer ("SLA for Tier 2") | correct (6 hours), 21 token events, **TTFT 695 ms**, total 723 ms |
| Follow-up in the same session ("And for Tier 3?") | correct (24 hours; it also restated Tier 2), memory showed `turns_seen 1`, TTFT 773 ms |
| Same Tier 2 question in a NEW session | **cache replay: TTFT 6 ms, total 15 ms**, 0 model calls |
| Rate limit (8 cached repeats right after) | 1 allowed, **7 blocked with 429**, `Retry-After: 58`; the earlier 5 requests in that minute used up the per-user cloud window (6/min) |
| Groq fails -> Gemini (container B, real Gemini) | answered correctly ("30-day money-back guarantee"), `model used = gemini-flash-lite`, `fallbacks_used = [groq-gpt-oss]`, TTFT 1,637 ms (includes the failed Groq attempt) |
**Real model calls used: 3 Groq (answers) + 1 Gemini (fallback) = 4; the invalid-key Groq call was rejected, not billed against quota.**
Tokens (container A, Groq): 3,119 in / 584 out. Cache events A: 3 exact hits, 2 exact misses; rate-limit rejections A: 4 by user window + 4 by IP window.
Limits of this test: n is tiny (one run, a handful of questions), so these are functional confirmations, not latency distributions; latency
includes this Mac's load; the semantic cache was not exercised with a real paraphrase; Groq/Gemini quota was not read back from the providers
(the count above is the app's own counter).
**Bugs this test found (both fixed, regression test added):** the metrics counted the Gemini fallback call as a Groq call (labelled the requested
model instead of the model that answered; the saved `counters_B` in the JSON shows the old wrong label and is annotated);
and `_count_llm_call` now counts one call per model actually used. Docker Desktop was not running when I started; I started the app
(I stopped no containers).

## Resume numbers
`docs/RESUME_NUMBERS.md`: every bracket in the plan's Step 1-4 resume bullets filled from a measurement, or marked NOT MEASURED / not available
(fallback success rate %, Recall@5 improvement, stage-level Opik tracing, "deployed"). Step 5 numbers are in the "Step 5" section below.

## Step 2 known gaps
- nginx stream route untested on real nginx; summaries are in process (lost on restart); facts extraction relies on a
  first-person regex then the 1B model (not measured for precision); background summarising competes with the next
  request for Ollama; multi-turn set is small (n=12 follow-ups) and Claude-drafted; the 30-case judge metrics were not
  re-run after Step 2 (no free-tier key available in this session); Anthropic adapter and cloud models were not
  exercised through the stream path live (unit tests only); run `npm test` and `npx tsc --noEmit` in `frontend/`.
- Scripts: `eval/bench_ttft.py`, `eval/run_multiturn.py`, `eval/bench_tokens.py`, results in `eval/results/`
  (`ttft-*.json`, `multiturn-*.json`, `tokens-*.json`).

## Next (only when the user says go)
Create the HF Space (needs the user's yes) and set its secrets. Deployment stays on hold; Docker only.



## Step 5: Opik tracing of every question + voice (2026-12-14)
Free usage only (existing Groq/Gemini keys, local Whisper/Piper, Opik and Ollama on this Mac). Nothing deployed. Tests: 269 Python
(`tests/test_tracing.py` 9, `tests/test_voice.py` 27 incl. a real WebSocket) and 14 frontend (`npm test`, `tsc` clean, build ok).
All speech below is **synthetic** (macOS `say` voices Samantha and Daniel, plus Samantha with 10 dB white noise), not recorded
people, so word error rates are optimistic. Machine: Apple M5, loaded (Docker VM with Opik/Supabase, other apps). One run each, n is small.

### 5a. Opik tracing (commit "Step 5a")
- `rag_system/tracing.py`: one trace per answered question, a span per stage, built from the stage events the request already
  records (`profiling.Timings.events`). Spans: `memory`, `rewrite`, `retrieval` (strategy, candidates, sources), `rerank` (scores),
  `tool_plan`/`tool_calls`, `prompt_gate`, `llm_call` (type llm: model, tokens, fallbacks, cost), and `cache_lookup` for a cache hit
  (exact or semantic). REST, stream and cache-hit paths are all traced. Off by default (`OPIK_ENABLED`), project `apexflow-live`.
- Fail-open: traces go through a bounded queue (200) to a daemon thread that owns the Opik client, so a down Opik cannot slow or break
  an answer (test points it at a closed port and checks the requests stay fast). A full queue drops traces and counts them.
- Privacy: text is run through the same redaction as answers (key shapes, JWTs, configured secrets) and cut to 2,000 characters;
  audio bytes, cookies and tokens are never attached (tested); voice traces carry the transcript only.
- **Live check** (`eval/trace_live_check.py`, `eval/results/trace-live-check.json`): 4 real questions through Groq (REST, stream,
  a follow-up, a repeat) gave **4 traces in Opik**: 5 spans (memory, retrieval, rerank, prompt_gate, llm_call), 5, 6 (the follow-up adds
  `rewrite`) and 1 (`cache_lookup`, the exact-cache repeat). Tracer counters: 4 sent, 0 dropped, 0 failed. Later the same project held
  181 traces (138 voice turns, 43 chats from the checks and tests).
- Known limit: the `rag` span of a voice turn also contains the paced playback time (it ends when the last sentence is sent).
  Tracing overhead per request was **not measured** (only that a closed port adds nothing visible in the test).

### 5b. Voice backend (commit "Step 5b")
- Protocol: one WebSocket per call (`/ws/voice`, flask-sock). Client sends 16 kHz mono 16-bit PCM frames plus small JSON control
  (`config`, `barge_in`, `end`); server sends JSON events (`ready`, `speech_start`, `thinking`, `transcript`, `sentence`, `barge_in_ack`,
  `turn_end` with per-turn latency marks) and binary audio frames (8-byte header: turn id + sentence index, then PCM).
- Auth: `POST /api/voice/ticket` (needs the normal login cookie) returns a signed ticket good for **30 s and one connection**
  (Redis `SET NX` when Redis is up, memory otherwise); the URL carries only the ticket. Origin is checked. Limits: 4 concurrent calls,
  one call per user, 300 s per call, 40 turns per call, 20 s per utterance, 64 KB per frame, 10 tickets per minute; each turn also goes
  through the normal per-user/IP chat limits and the cloud daily budget.
- Endpointing: Silero VAD (per-call instance), speech starts after 3 voiced frames (96 ms), ends after 600 ms of silence, 250 ms
  minimum speech, pre-roll so the first word is not clipped.
- STT registry (`rag_system/voice.yaml`, same idea as the model registry): `local-whisper` (faster-whisper base.en, int8, default, audio
  stays on the machine) and `groq-whisper` (free tier; docs list 20 requests/min and 7,200 audio-seconds/hour, checked today, not verified
  by a quota error); cloud STT is refused in Private mode and counts against the cloud budget. TTS: Piper `en_US-lessac-medium`, local.
- The answer is the existing RAG pipeline with a voice instruction (short plain sentences, no markdown, numbers as spoken); spoken
  answers have their own prompt version in the cache bucket, so they never mix with typed answers.
- Each sentence is checked **before** it is synthesized: citation tags stripped, markdown/bullets removed, and numbers the retrieved evidence
  does not contain are dropped (if nothing is left the voice says the standard "I don't have that information"). Secrets are already
  redacted by the stream guard. Splitter tests cover `10:00 a.m.`, `$150.00`, `Dr.`, `e.g.`, `2.5`, "Yes."
- Audio is sent at most 1.5 s ahead of playback (found in measurement: unpaced, TTS finished in under a second and a barge-in
  arrived after the server was already done). Barge-in: the client stops playback itself and sends `barge_in`; the server also detects
  speech over the answer; either cancels generation (closes the model stream) and stops sending audio.

### 5c. Browser client (commit "Step 5c")
AudioWorklet capture with `echoCancellation`/`noiseSuppression`, 16 kHz down-sampler, ordered playback queue with a turn gate that drops
late frames of a cancelled answer, local energy barge-in, call panel with a speech-to-text choice and last-turn latency. Unit-tested:
resampler, frame parser, barge-in detector, turn gate. **Not run with a real microphone and speakers**: no browser audio test was done,
so echo handling and the local barge-in threshold are untested in practice.

### 5d. Measurements (`eval/voice_bench.py`; results `eval/results/voice-*.json`)
End of speech to first audio, measured by the client at real-time pace (the clock starts when the last speech frame is sent; the
audio is received, not played, so add browser playback start):

| config (16 questions unless noted; all cache misses) | p50 | p95 |
|---|---|---|
| cloud: local Whisper + Groq gpt-oss-20b + Piper | **1,990 ms** | **2,391 ms** |
| same, repeat of the same questions (answer cache hit) | 1,057 ms | 1,133 ms |
| cloud STT too (Groq Whisper), n=6 other questions | 2,082 ms | 2,581 ms |
| fully local: Whisper + Ollama llama3.2:3b + Piper, n=6 (Private) | 2,716 ms | 3,019 ms |

Where the time goes (server marks, p50, cloud config): end-of-speech wait **577 ms** (the 600 ms silence rule, its own row), speech-to-text
419, retrieval+rerank+Groq first token 909, first sentence complete +18, first TTS chunk 144. From the moment the end of speech is
declared it is 1,478 ms p50 / 1,878 p95. Local 3B: first token 1,121, first sentence +298, TTS 219. A second full run of the cloud
config gave p50 2,050 ms (noise between runs is about 60 ms).
- Barge-in (server side, n=3 each, synthetic): via control message the answer stopped in **0.9 ms p50 (max 28 ms)** and no audio frame was sent
  after the ack; via the server VAD the ack came **132 ms** after the first voiced frame of the interruption (130-134 ms). The browser's own
  stop (local energy detector) is **not measured**.
- Speech-to-text word error rate, same 16 questions (162 words) per set, synthetic: clean Samantha **local base.en 3.70% vs Groq
  Whisper large-v3-turbo 1.23%**; Daniel 3.09% vs 1.85%; with 10 dB white noise 11.73% vs 8.02%. Median STT time 431 ms local vs 351 ms
  Groq. Typical local mistakes: "SLA" heard as "law"/"Slava", "ApexFlow" as "Apex Flow" (normalised in the score), a brand name lost in noise.
  Real human speech will be worse; ~10 recorded clips from the user would give a true number (not done).
- Spoken answers, same deterministic check applied to typed and spoken answers (expected figures present / declines are short): voice **14/16**
  vs typed **14/16** on the same 16 questions (13 answerable + 3 unanswerable); both miss the same two where the check wants every number
  of the reference (4088 error code; billing retry days 3, 5, 7) and the short spoken answer gives one. All 16 spoken answers were clean (no
  citation tags or markdown), median 11 words. An earlier run of the same config scored 12/16: one STT error ("SLA" heard as "law",
  so the answer declined) and one model decline (temperature 0.7). Fully local 3B: 5/6. This is the deterministic part of the Step 3
  eval on 16 cases; the judged Opik eval (hallucination etc.) was **not** run on voice answers (free-quota cost).
- Voice traces in Opik: 138 `voice_turn` traces, each with `vad`, `stt`, `rag` (retrieval/rerank/llm_call/cache spans nested under it),
  `first_token`, `tts_first_chunk` (and `barge_in` when cancelled), `eos_to_first_audio` in the trace metadata.

### 5e. Docker (image `apexflow:voice`, 3.28 GB vs 2.51 GB before; Piper voice and Whisper base.en baked in)
`eval/voice_docker_smoke.py`: auth ON, ticket without login **401**, login 200, one spoken question answered with audio **2,578 ms** after
end of speech (cold, first call in the container), spoken text correct ("10 a.m. to 3 p.m. EST"), re-used ticket refused. Compose passes
`VOICE_ENABLED`, `OPIK_ENABLED`, `OPIK_URL` (default `host.docker.internal:5173`). **Opik traces from inside the container: verified** after the
ClickHouse restart (see incident): re-run gave first audio 1,853 ms after end of speech, and one new `voice_turn` trace in Opik with spans
vad, stt, rag, first_token, llm_call, retrieval, rerank, memory, prompt_gate, tts_first_chunk.

### Incidents / honesty notes
- ClickHouse (Opik) was OOM-killed (exit 137) again while the Docker image was building. I started it again (no container was stopped by me);
  it came up "healthy" but with no network endpoint, so Opik's backend cannot reach it (queries return 500). Fixing it needs a restart of
  that container; I restarted only it after the user's yes, the backend went healthy again and all 181 earlier traces were still there.
- A shell command of mine printed the seeded test accounts' passwords (comment lines in `~/.apexflow-demo-users.env`). They are local test
  accounts only; re-run `scripts/seed_users.py` if they should be rotated.
- `pip install` of Opik pulled `openai` 2.x / `tokenizers` 0.22, which broke repo pins; repaired (`openai<2`, `tokenizers<0.22`);
  `pip check` still lists Opik's own `litellm` wanting the newer ones (only its LLM-judge features, not tracing).
- The Ollama on port 11434 was already running (the Ollama app); I did not start or stop it.

## MongoDB data layer, Express retired (2026-12-14)
Asked for: Flask talks to MongoDB directly (pymongo, `MONGO_URI` in `.env`), Express retired, accounts and chat summaries in MongoDB, Chroma + Redis kept,
`rag-mongodb` container left alone. Free tier only (Atlas M0), no local Mongo container, no deployment.

**Built (commits aabe0ca, f3064d7 + this one)**
- `rag_system/db/mongo.py`: one lazy pymongo connection, 5 s server-selection timeout, errors report only the exception type (never the URI). `MONGO_URI` is in
  the redaction list (`guardrails.collect_literals`) and `repr=False` in settings. `MONGO_URI=memory://` = in-process mongomock for offline smoke runs only.
- Accounts: `AuthStore` now uses collections `auth_users` (unique email) and `auth_refresh`; same methods. A 5 s per-process cache sits on `get(user_id)`
  (it runs on every authenticated request); role change, password reset and delete clear it. Measured `/auth/me` 0.9 ms average (offline fake DB, so it says nothing
  about Atlas latency). **SQLite is gone**; accounts come back from `SEED_USERS` at boot, `scripts/seed_users.py` writes to MongoDB.
- Chat sessions (`chat_sessions`: owner + messages) and rolling summaries (`chat_memory`: turns capped at 40, summary, folded) are written through to MongoDB; the
  in-process LRU stays the hot path and a miss reads through. Two traps covered by tests: the session **owner persists** (otherwise after a restart the first caller
  to send a session id would own it and read its summary) and `has_history` **reads through** (otherwise a restarted session with a summary looks context-free
  to the answer cache). Mongo errors fail open.
- Tools: `MongoToolClient` (`rag_system/clients/mongo_tools.py`) keeps the tool names and shapes (`team_profile`, `team_insights`, `investment_profile`,
  `investment_insights`, `sector_profile`, `consultations`) and reads the collections Express used (`teammembers`, `investments`, `sectors`, `consultations`).
  Lookups escape the input (Express built a RegExp from the query string, so `.*` returned everything). `scrape_page` is **dropped** (it returned fake data).
  No HTTP hop, no bearer token: the `api_*` and `backend_enabled` settings are gone.
- Express (`backend/src`, package files) removed; `backend/documents/` stays (knowledge base; the engine loads it from disk, the HTTP zip download is gone).
  Compose never had Express or Mongo services; it now passes `MONGO_URI`/`MONGO_DB` through (required, no default). `scripts/seed_tool_data.py` is the old seed
  ported to Python, **insert-if-empty, never deletes** (the Express seed wiped all four collections on every start).
- Privacy note: session messages and summaries now sit in your Atlas cluster, including those from Private-mode chats; Private mode still keeps the *model* local.
- Tests: 277 Python pass with no database (mongomock); new `tests/test_mongo_tools.py`, `tests/test_mongo_state.py` (restart = two service instances on one DB).

**Live check against Atlas (passed, `eval/mongo_e2e.py`, result in `eval/results/mongo-e2e.json`)**
- The first Atlas password was refused for a while (an auth error on an unchanged `.env`); after the user re-entered it, everything below ran on the real cluster
  (free M0, db `rag_db`, which already held the 4 tool collections: team 4, clients 100, sectors 5, consultations 150, so nothing was seeded).
- Sign-in as a seeded test account: wrong password 401, `/auth/me` 200, refresh rotation 200, replayed refresh token 401.
- Tool question ("Who is Marcus Vance..."): Groq called `team_profile` and `team_insights` (both ok) and the answer contained the role stored in MongoDB.
- Summary: after 4 turns with a tiny history budget, `chat_memory` held a summary (2 turns folded). The server was restarted with a NEW JWT secret and logged in
  again (accounts come from MongoDB). The follow-up on the same session reported `has_summary: true`, `turns_seen: 4`. A second test user on the same session id got 404
  (owner survived the restart).
- `/auth/me` averaged 2.1 ms over 20 calls with the 5 s user cache (Atlas round trips are hidden by it; uncached cost not measured).
- Finding (older than this change): summaries always run on the LOCAL model, so the public cloud-only config (`models.public.yaml`) can never fold a summary
  ("Private mode is on" error, logged). The e2e therefore uses `models.yaml`. Worth fixing if the public demo should have rolling summaries.
- Left behind in Atlas by the test runs: 3 test accounts (`auth_users`), their sessions/summaries (`chat_sessions`, `chat_memory`). Harmless, test-only.
- Not re-run on this change: the Docker voice smoke (`eval/voice_docker_smoke.py` does not pass `MONGO_URI` into the container yet) and the load test (uses `memory://`).
- The Atlas password was pasted in chat, so it sits in this conversation's transcript: rotate it in Atlas.
- `rag-mongodb` (old local container) was not touched; waiting for the user's decision.

## Step 6: switchable RAG strategies (2026-12-14), built natively, no evaluation
**EncouRAGe was not adopted** (findings reported to the user first, who approved the native route). Apache-2.0, Python >= 3.12 (we run 3.9 locally and 3.11 in
Docker), no vLLM or GPU strictly needed (its runners accept any OpenAI-compatible `base_url`), but it builds its own in-memory Chroma and re-embeds all documents
whenever a RAG object is built, calls the model through its own runner (bypassing our router, fallbacks, Private mode, streaming, guardrails and tracing) and is
batch-evaluation oriented with heavy dependencies (mlflow, qdrant, bert-score ...). Not verified: whether Groq/Gemini/Ollama accept its vLLM-style request fields.

**What exists now** (`rag_system/engine.py`, `rag_system/models.py`): the dropdown and `strategy` field already existed (`/api/strategies`, `strategy` on every chat
path, and it was already part of the answer-cache key); this step added strategies and made rerank a per-strategy rule.
| id | what it does | rerank |
|---|---|---|
| `hybrid` (DEFAULT, "current pipeline") | semantic + BM25 fusion | per `ENABLE_RERANKING`, as before |
| `semantic`, `multi_query`, `decomposed` | unchanged | per `ENABLE_RERANKING`, as before |
| `base` | vector search only | no |
| `bm25` | keyword search only | no |
| `hybrid_bm25` | semantic + BM25 fusion | no |
| `reranker` | vector search over 3x top_k, cross-encoder rerank | yes |
| `hyde` | the model drafts a hypothetical answer (through our router), search with question + draft; falls back to the question if the draft fails | no |
| `summarization` | searches an in-memory index of extractive summaries (lead words + keywords, no LLM, deterministic), answers from the ORIGINAL chunks | no |
- Summaries are extractive on purpose: one LLM call per chunk would burn the free quota (cloud) or take minutes (local 3B). It is not LLM-abstractive summarisation.
- HyDE adds one extra model call per question (counts against the same free tiers); other strategies add none.
- Access tags apply to every strategy: dense and summary searches filter by owner inside Chroma, BM25 uses the per-user index. Cache key already contained the strategy
  (a different strategy never reuses another's cached answer; tested for all six new ones). Unknown strategy values fall back to the default.
- UI: the existing dropdown now shows readable names, default first; voice calls take the strategy from the chat panel (`config` message), default `hybrid`.
- Tests (`tests/test_strategies.py`): every strategy returns cited documents and a prompt with `[Document 1]`; access tags hold for all 10; BM25 keyword-only, no rerank
  call for the non-rerank strategies, reranker trims to top_k, summaries never leak into the prompt, summary index follows new documents, HyDE draft and fallback,
  switching per request through `/api/chat`, default unchanged, cache key per strategy, voice picks a strategy. 322 Python + 14 frontend tests pass, tsc clean.
- Live smoke (not an evaluation): all seven strategies (default + six new) answered a question over HTTP with 5-7 sources each on Groq; one call hit the 10/min
  cloud rate limit and passed on retry. No quality comparison was made and none is claimed.

## New chat UI (2026-12-14)
The chat screen was rebuilt to a layout the user pointed at (a third-party chat app: icon rail, chat list, centre composer, right suggestions panel). Layout and
style only; ApexFlow name, mark, wording and colours are our own (no assets or copy taken). All logic in `ChatInterface.tsx` (streaming, sessions, upload, voice, auth,
strategy/model state) is unchanged; only the rendered markup moved into `frontend/src/components/shell/`.
- Left: icon rail (Chats, Models, Tools, Voice) + a panel per tab. Chats = search, counts, list, delete, New chat. Models = model, retrieval strategy, Private mode, smooth
  streaming, transport. Tools = the MongoDB-backed tools. Voice = the call panel. Account menu with Sign out at the bottom of the rail (the old floating chip is gone).
- Centre: empty state, messages, and a composer (upload, voice, strategy picker, model picker, send/stop) with a status line. Right: Suggestions (starter questions, topics)
  and Run (latest tool calls, runtime info, refresh). Top bar: sidebar toggles, title, copy latest answer, connection dot, light/dark switch (remembered in the browser).
- Chat titles are the first question, stored only in this browser (`rag.ui.titles`); the server keeps no titles, so older chats show "Chat <id>" until opened.
- Below 900 px the side panels are hidden (not redesigned for phones). Not done: agents tab (we have no agents), a landing page.
- Checked in a browser at 1440x860 in light and dark: empty state, a real question and answer with source cards, Models and Voice panels. tsc clean, 14 frontend tests pass.

## README, screenshots and walkthrough video (2026-12-14)
- README rewritten for a first-time reader: demo GIF, six screenshots, architecture diagram, two ways to run it (Docker, or native with
  `MONGO_URI=memory://` and no Atlas), tests, and a plain "Limits" section. Removed stale claims (Python 3.10+ only, "no data leaves the
  machine", FAISS, Hugging Face Space and proxy notes). Numbers are not repeated there; it links to `docs/RESUME_NUMBERS.md`.
- Media in `docs/media/`: captured from a real run on a clean in-memory database (no Atlas data, sign-in off, Groq free tier, 3 questions).
  The video is silent with on-screen captions (about 2 minutes, H.264 1280 px, 2 MB); the voice panel is shown but no microphone was used.
- Checked by running: `docker compose config`, and the native path (`python run.py` with `memory://` answered `/readyz` and served the UI).
  Not run: a fresh `docker compose up --build` from scratch.
- Found while recording and fixed in the UI: source cards showed rerank logits as percentages (e.g. -1130%), unranked strategies (BM25-only,
  base RAG) showed "100% High", the Run tab showed `llama2` as the model, and one starter question got "I don't have that information".
- Seen but not fixed: in a single chat, a second question sometimes also repeats the answer to the first (the model answered both); a new chat per
  question avoids it. Reloading an old chat shows the answer but not its source cards or tool calls (history stores text only).
