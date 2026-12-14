# Resume bullets for Steps 1-4: every bracket filled from a measurement, or marked

Source of each number: `docs/PROGRESS.md` and the file named in brackets. Test users are always **Claude-simulated** (LLM-drafted), never "users".
Machine for all timings: Apple M5 Mac, shared with Docker containers (loaded). Nothing is invented; "NOT MEASURED" means do not write a number.

## Step 1: model registry
Plan bullet: *Built a config-driven model registry serving local LLaMA (Ollama) and [N] cloud models behind one streaming and tool-calling interface; adding a model takes one config entry, and provider fallback kept [X]% of requests answered under injected outages.*

| bracket | value | evidence |
|---|---|---|
| [N] cloud models | **2** free-tier models (Groq `gpt-oss-20b`, Gemini 3.5 flash-lite). An Anthropic adapter exists but was never run live and is not configured: do not count it | `rag_system/models.yaml`, `models.public.yaml`; both answered with tool calls live (PROGRESS, Step 1) |
| "one config entry" | **True, measured by diff**: registering the local `llama3.2:3b` was one 8-line YAML entry (commit 7f8c9f1; the rest of that commit was eval scripts), no provider code | `git show 7f8c9f1 -- rag_system/models.yaml` |
| [X]% kept answered under injected outages | **NOT MEASURED as a rate.** What exists: unit tests of the fallback chain, circuit breaker and "no fallback after the first token" (`tests/test_llm_registry.py`); a live cloud-to-local fallback on a bad key (Step 1); and on 2026-12-14 one real request with an invalid Groq key was answered by Gemini (1 of 1, `eval/results/e2e-real-docker.json`). One request is not a rate. A real rate needs a fault-injection run (N requests, provider killed) that has not been run | |

Safe wording now: "...with automatic provider fallback (verified live on a real Groq failure, falling over to Gemini)". Do not write a percentage.

## Step 2: streaming and memory
Plan bullet: *...typed SSE token streaming with a client-side frame pacer and conversation memory..., raising follow-up answer accuracy from [A]% to [B]% and cutting prompt tokens per turn by [X]%.*

| bracket | value | evidence |
|---|---|---|
| [A]% -> [B]% follow-up accuracy | **69.2% -> 80.8%** with the default 3B (16 Claude-simulated conversations, 26 follow-up turns, substring scoring, temperature 0). For the 1B it was 42.3% -> 69.2%. n=26: one question = 3.8 points | `multiturn-v2-nomem-3b.json` vs `multiturn-v2-final3-3b.json` (PROGRESS, Step 3 close-out) |
| [X]% fewer prompt tokens per turn | **-27% on the 1B** (900 -> 654 mean prompt tokens, one 12-turn conversation, n=9 turns). **0% on the 3B**: its history never exceeds the budget. The 12-conversation Step 2 figure was only -4% / -10.7%. So a single headline "X%" would overstate it: quote the 1B number with its scope, or leave tokens out | `tokens-3b-*.json`, Step 2 table |
| Streaming | TTFT p50 **735-1058 ms (full REST answer) -> 231-235 ms (first token)**, 1B, 30 questions, two runs, quiet machine. Re-measured on a loaded machine: 3B first token ~1.2-1.5 s vs 2.9 s full answer | `ttft-*.json`; real Groq through Docker 2026-12-14: first token 695-773 ms (n=2) |
| Frame pacer | the real-browser test showed **no meaningful smoothness difference** (2.3 vs 3.1 ms std); only a synthetic bursty simulation shows a gain. Do not claim smoothness | PROGRESS, Step 2 |

## Step 3: evaluation suite
Plan bullet: *Built an evaluation suite of [N] test cases from [P] Claude-simulated user personas ([M] hand-verified), scored and traced in Opik (...) as a CI regression gate; tuning hybrid fusion and reranking raised Recall@5 from [A]% to [B]% and cut hallucination rate from [C]% to [D]%.*

| bracket | value | evidence |
|---|---|---|
| [N] test cases | **68 single-turn + 16 multi-turn conversations (26 follow-up turns)**, 84 scored items | `eval/dataset_v2.jsonl`, `eval/multiturn_v2.jsonl` |
| [P] personas | **8** persona entries (7 named personas + a neutral baseline); all Claude-drafted | `eval/personas.yaml` |
| [M] hand-verified | **59 of 68** single-turn cases (the 9 tool cases were not verified); the multi-turn set was not verified | `eval/verified.json` |
| "scored and traced in Opik" | **Scored in Opik: yes** (Hallucination, Answer Relevance, Context Precision/Recall; dataset and experiments in Opik). **"Every retrieval, rerank and model step traced": DONE on 2026-12-14 (Step 5a)**: every answered question (REST, stream, cache hit) is one Opik trace with spans for memory, rewrite, retrieval, rerank, prompt gate, model call (and tool calls / cache lookup); 4 real questions were read back from Opik as 4 traces with 1-6 spans each; it is off by default and fail-open. Not measured: tracing overhead | `eval/results/trace-live-check.json`; `tests/test_tracing.py` |
| CI regression gate | **True and proven**: green on GitHub Actions, and a deliberately broken retrieval (`top_k=1`) turned the same job red (recall@5 0.75 < 0.95). The gate uses no LLM | runs 49130563176 (green), 49131915516 (red) |
| [A]% -> [B]% Recall@5 | **NOT AVAILABLE: no improvement exists.** Recall@5 is 1.000 before and after on this 3-document, 11-chunk corpus (saturated). What did change: the reranker raised Recall@1 from 72.2% to 77.8% and MRR from 0.954 to 1.0 (ablation, 36 answerable questions) | `eval/results/ablation.json` (`norerank` vs `baseline`) |
| [C]% -> [D]% hallucination | **43.0% -> 29.7%** (Opik Hallucination metric, 30 cases, Gemini free judge, local 1B). This came from the answer-gate, tool-gating and prompt fixes, **not** from tuning fusion or reranking, so the plan's wording ("tuning hybrid fusion and reranking ...") would be wrong. A later, differently judged result: judged faithful 79.3% -> 86.2% (1B) and 93.1% (3B) on 58 cases | `COMPARISON.txt`; `judged-*.json` |
| Judge quality | judge vs 50 hand labels: agreement 94% (correct, kappa 0.85), 84% (faithful, kappa 0.61, lenient). Labels were Claude-drafted and reviewed by one person | `eval/calibration/agreement.json` |
| Model effect | judged correct 77.6% (1B, fixed) -> **98.3%** (3B, fixed), 58 cases | PROGRESS, "Larger local model" |

Honest bullet: "Built a 68-case + 16-conversation evaluation set from 8 Claude-simulated personas (59 of 68 hand-verified), calibrated the LLM judge against 50 human labels (kappa 0.85), and gated CI on a deterministic retrieval regression check that I verified fails when retrieval breaks; answer fixes cut Opik-measured hallucination from 43% to 30%."

## Step 4: production layer
Plan bullet: *Hardened and deployed ApexFlow with JWT auth and role-based document access, Redis rate limits and exact plus semantic answer caching; load tests held p95 latency at [X] ms for [N] concurrent users, and caching served [Y]% of repeat queries [Z]x faster.*

| bracket | value | evidence |
|---|---|---|
| "deployed" | **NOT DONE. Docker image and compose only; nothing is hosted publicly** (Hugging Face Docker Spaces are paid for this account; deployment was put on hold by the user). Say "containerised", not "deployed" | PROGRESS, Hosting update |
| JWT auth, role-based access | built and tested: 31 auth tests, 14 document-access tests (they fail without the Chroma filter) | `tests/test_auth.py`, `test_access_control.py` |
| [N] concurrent users | **10** concurrent Claude-simulated users (Locust), 90 s, one gunicorn worker, **stub LLM** (150 ms first token + 8 ms/token). No larger N was run | `eval/results/loadtest-cache-on.json` |
| [X] ms p95 | at 10 users, stub LLM: **time to first token p95 340 ms**; whole answer **p95 36 ms on a cache hit, 560 ms on a miss**; 0 errors in 648 answers. These measure our layers (auth, limits, cache, retrieval, rerank), not a real model | same file |
| [Y]% served by cache | **78.2%** of all answers (507 of 648) on a synthetic mix (60% from 8 popular questions, 25% long tail, 15% never-seen variants). The hit rate on *repeated* questions specifically was not logged separately, so do not call it "of repeat queries" | same file |
| [Z]x faster | stub LLM: hit vs miss p50 **16 ms vs 420 ms = 26x** (p95 36 vs 560 = 15.6x). Real Groq via Docker: miss 837 ms vs repeat 4 ms (~200x) but **n=1 each**, so quote it only as an example | `loadtest-cache-on.json`; `e2e-real-docker.json` |
| Cost with vs without caching | $0 by design (free tiers). **Free-tier model calls per 1,000 answers: 1,009 without cache vs 219 with = -78%** on that mix | `loadtest-cache-off.json` |
| Requests blocked in the abuse test | real limits, stub model: one user's 60-question burst **55 blocked, 5 allowed**; four users on one IP **80 of 80 blocked**; 30 password guesses **27 blocked** and the correct password also refused during the lockout | `abuse-real-limits.json` |
| Real-model check | 2026-12-14, Docker, real Groq/Gemini: answers correct (collaboration hours, Tier 2 SLA 6 h, Tier 3 SLA 24 h follow-up, refund 30 days), stream, exact cache, per-user limit and Gemini fallback all worked; 4 real model calls in total | PROGRESS, "Real-model Docker test" |
| Semantic cache | honest limit: threshold 0.97 (chosen from data) so it only catches near-identical rewordings: paraphrase hit rate 4% at 0.97 (42% at 0.90, but 5 of 24 near-miss pairs wrongly hit there). The exact cache does the work | `cache_threshold.json` |

Honest bullet: "Added JWT auth with role-based, per-user document access (tests fail if the retrieval filter is removed), Redis rate limits that fail closed, and exact + semantic answer caching; in a 10-concurrent-simulated-user load test against a stub LLM, p95 time-to-first-token was 340 ms, 78% of answers came from cache (26x faster at p50), and model calls per 1,000 answers fell 78%; an abuse test blocked 55 of 60 burst requests. Containerised with Docker (not deployed)."

## Step 5: voice + tracing
All speech is synthetic (macOS `say` voices, one noisy variant), not recorded people. M5 Mac, loaded. Details: PROGRESS "Step 5". Wording is deliberately not written yet.

| item | measured value | evidence |
|---|---|---|
| End of speech to first audio, cloud config (local Whisper + Groq gpt-oss-20b + Piper), 16 questions, all cache misses | **p50 1,990 ms, p95 2,391 ms** (client-measured, audio received not played; a second run gave p50 2,050). Of that, **577 ms is the 600 ms silence rule** (from the end-of-speech decision: p50 1,478 / p95 1,878) | `voice-latency-cloud.json` |
| Breakdown p50 | silence wait 577, speech-to-text 419, retrieval + rerank + first model token 909, first sentence +18, first TTS chunk 144 ms | same |
| Same questions again (answer cache) | p50 1,057 ms, p95 1,133 ms | `voice-latency-cloud-cache-hit.json` |
| Cloud speech-to-text (Groq Whisper), n=6 | p50 2,082 ms, p95 2,581 ms (n is small) | `voice-latency-cloud-stt.json` |
| Fully local (Whisper + llama3.2:3b + Piper), n=6 | p50 2,716 ms, p95 3,019 ms | `voice-latency-local.json` |
| Barge-in stop time | server side, n=3 per path: **0.9 ms p50 (max 28 ms)** for the control message; VAD path acknowledged **132 ms** after the first voiced frame. **Browser-side stop: NOT MEASURED** (no real mic/speaker test) | `voice-bargein.json` |
| Word error rate local vs cloud (same 16 questions, 162 words) | clean: local base.en **3.70%** vs Groq large-v3-turbo **1.23%**; second voice 3.09% vs 1.85%; 10 dB noise 11.73% vs 8.02%. **Synthetic speech: optimistic.** No recorded human clips exist | `voice-wer.json` |
| Voice answers through the eval | only the deterministic check, 16 cases: **14/16 spoken vs 14/16 typed** (same two misses, caused by the checker wanting every reference number); 16/16 clean (no citation tags/markdown). The judged Opik eval on voice answers was **not run** | `voice-latency-cloud.json`, `voice-text-baseline.json` |
| Voice tracing | 138 `voice_turn` traces in Opik with spans vad, stt, rag, first_token, tts_first_chunk (+ barge_in), model/retrieval spans nested under rag | `voice-traces.json` |
| Inside Docker | auth on, ticket 401 without login, spoken answer 2,578 ms after end of speech on the cold first call (1,853 ms on the re-run), re-used ticket refused, and the voice turn appeared in Opik as a trace with 10 spans from inside the container | `voice-docker-smoke.json` |
| Not done | recorded-human WER; browser microphone/echo test; judged eval on voice; hosted/deployed voice | |
