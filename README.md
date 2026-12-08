---
title: Autonomous Agent API
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

<div align="center">

# 🤖 Autonomous AI Agent

**An AI agent where the LLM is the brain and tools are its hands: it decides on every message whether to answer, which tools to call, or when to run parallel deep research, then checks its answers against the sources.**

[Live Demo](https://autonomous-agent-ten.vercel.app/) · [Backend (HF Spaces)](https://huggingface.co/spaces/Ayush0110/autonomousagent) · [ToolForge (related: fine-tuned tool router)](https://github.com/ayushh0110/toolforge)

</div>

---

## What it does

- **The LLM decides.** There is no router: on every message the model chooses to answer from its own knowledge, call one or more tools, or call `deep_research`. Native function calling, no hand-written JSON protocol.
- **10 tools**: web search, a URL reader, weather, calculator, Wikipedia, dictionary, translation, unit conversion, date/time, and `deep_research`, which researches several topics of a big request in parallel and hands the notes back to the LLM.
- **Remembers the conversation**: recent turns are sent with every request, so follow-ups like "and what about Osaka?" work, and a small user profile (name, preferences) is kept in the browser.
- **Checks answers** against the tool results they came from, with a separate (stronger) critic model, and rewrites them when it finds unsupported claims.
- **Streams progress** to the UI over Server-Sent Events: you see each tool call and research topic as it happens.
- **Shows its free quota** in the header (how much of the shared Groq free tier is left, and when it frees up), and lets visitors **use their own Groq key** when the demo quota runs out.
- **Is measured**: a versioned eval set checks the tools the LLM chooses and the answers it gives, with tool outputs recorded so runs are repeatable.

---

## Architecture

```
POST /chat  or  POST /chat/stream (SSE)
 │
 ├─ Memory analyzer (1 LLM call) ──────────────────── runs in parallel ──┐
 │                                                                       │
 ├─ ToolAgent — the LLM, with all 10 tools offered                       │
 │    turn 1..N: LLM decides ─┬─ answer directly ───────────────► done   │
 │                            ├─ call tools (weather, search, …)         │
 │                            │    → results back as tool messages → …   │
 │                            └─ call deep_research(goal, topics)        │
 │                                 topics researched IN PARALLEL by a    │
 │                                 research agent (same loop, basic      │
 │                                 tools only) → notes back to the LLM   │
 │                                 → the LLM writes the structured answer│
 │                                                                       │
 ├─ Critic (only if tools returned data)                                 │
 │    grounded? ─ no ─► refine once ─► re-check                          │
 │                                                                       │
 └─ result + memory extraction ◄─────────────────────────────────────────┘
        │
        ▼
React frontend (Vite)
 ├─ ChatUI: sends the last 8 messages as history, reads the SSE stream
 ├─ LiveProgress: tool calls / research topics / answer check as they happen
 └─ AgentPanel: what the LLM chose, confidence, metrics and the full trace
```

Every log line carries the request id (also returned to the client), including
lines written from worker threads.

### Typical cost per query

| The LLM chose | LLM calls | Example |
|---------------|-----------|---------|
| answer directly | 1 (+1 analyzer) | "tell me a joke", "explain recursion", "what's my name?" |
| tools | 2–4 (+1 analyzer) | "what's 15% of 2850?" → calculator → answer → check |
| deep research | ~15–18 | "plan a 3-day trip to Lisbon" (15–40 s, topics in parallel) |

Offering all tools costs about 1,300 extra prompt tokens per request, but no
extra calls: the decision happens in the same call that answers.

On Groq's free tier each key allows 8,000 tokens per minute and 200,000 per
day. One deep research request needs more than a minute's worth, so its latency
is mostly waiting for token budget. More keys (`GROQ_API_KEY_2` … `_9`) spread
the load; when every key is out for longer than 30 s (for example the daily
limit), requests fail fast with a "usage limit, try again in N minutes" answer.

Measured on the eval set (58 cases): **96.6% pass**, the LLM picks the right
mode (direct / tools / research) in 96% of cases, 3.5 LLM calls on average,
median latency 1.1 s when answering directly, 3.5 s with tools and 37 s for deep
research (see [evals/](evals/README.md)).

---

## Components

### Tool agent — `app/agent/tool_agent.py`
One loop built on the provider's native function calling (`tools`,
`tool_choice`, parallel tool calls). No hand-written JSON protocol, and no
router in front of it: the system prompt explains when to answer directly,
when to use which tool, and when a request is big enough for `deep_research`.

- Multiple tool calls in one turn execute concurrently, results keep call order.
- Budgets: `MAX_AGENT_STEPS` LLM turns and `MAX_TOOL_CALLS` executions per run;
  over-budget calls get an error result (every call id still gets a reply).
- The last turn withholds tools so the model must answer.
- Request-scoped cache for duplicate calls; malformed tool calls (Groq
  `tool_use_failed`) are retried, then tools are withdrawn.
- `web_reader` only accepts URLs that already appear in the conversation (from
  the user or from search results), so the model can't fetch made-up links.

### Critic — `app/agent/critic.py`
Runs only when tools returned data, and checks the answer against exactly those
results (grounding, faithfulness, completeness, specificity). A high-severity
issue triggers one rewrite, which is checked again. It uses its own model
(`GROQ_CRITIC_MODEL`, default `openai/gpt-oss-120b`) and **fails closed**: if the
check can't run, the answer is reported as `unverified` instead of passing.

### Deep research — `app/agent/research.py`
A tool like any other, which the LLM calls with a goal and the topics it wants
researched (if it gives none, one LLM call proposes them). Each topic is
researched in parallel by a research agent: the same tool-calling loop with
the basic tools but not `deep_research`, so it can't recurse. Topics share one
tool budget, and weak results are retried with a broader search. The notes go
back to the answering LLM, which writes the final structured answer and works
out the parts that follow from them (itinerary, budget totals,
recommendation). Nested tool calls stream to the UI and appear in the trace.

### Conversation context — `app/agent/context.py`
System prompt + user profile + session context, then the last
`MAX_HISTORY_TURNS` messages (truncated), then the query.

### Memory
- **Conversation history**: the last `MAX_HISTORY_TURNS` messages, sent by the browser with each request.
- **Profile / session** (browser localStorage / sessionStorage), extracted from
  each message by the memory analyzer and sent back as context.

The server keeps no per-user state, so it can restart or scale without losing anything.

### Tools — `app/tools/`

| Tool | Source | What it does |
|------|--------|-------------|
| `web_search` | DuckDuckGo (ddgs) | Web and news search |
| `web_reader` | httpx + readability | Extracts facts from a URL (blocks private/internal addresses) |
| `weather` | wttr.in | Current weather + 3-day forecast |
| `calculator` | AST evaluator | Arithmetic, roots, trig, logs, factorials (size-limited) |
| `wikipedia` | Wikipedia API | Encyclopedic summaries |
| `dictionary` | Free Dictionary API | Definitions, phonetics, examples |
| `translate` | MyMemory API | Translation between 30+ languages |
| `unit_converter` | Built-in tables | Length, weight, temperature, volume, … |
| `datetime` | Python `zoneinfo` | Current time, time zones, date differences |
| `deep_research` | the tools above, in parallel | Researches several topics of a big request at once |

Each tool declares an input schema; the registry turns it into a
function-calling definition, validates inputs and coerces numeric strings.

### Quota meter and own keys — `app/llm/quota.py`
The header shows how much of the shared free tier is left. Groq reports
requests per day exactly in its response headers, but tokens per day (the limit
that usually runs out) only appear in 429 errors, so daily tokens are an
estimate: the highest of tokens counted in the last 24 h, requests used today ×
average tokens per request, and the exact figure from a recent 429. Stale keys
are re-checked with one tiny request when the meter is opened. When every key
is used up, the UI shows when the first one frees up (from Groq's own retry
hint) and offers the visitor's own key.

A visitor's own key is stored only in their browser and sent as an
`X-Groq-Api-Key` header with their requests. The server uses it for that
request only (never the shared pool), never stores or logs it, and shows that
key's own quota instead of the pool's.

### LLM client — `app/llm/groq_client.py`
Multi-key rotation (most-rested key first) and thread-safe per-key throttling.
On a 429 the key is benched for Groq's "try again in Xs" hint (with an
exponential floor when parallel calls keep colliding) and the call moves to
another key; it only waits when every key is benched. Counts calls per request.

---

## Evals

```bash
python -m evals.run_eval            # live LLM, replayed tool outputs
python -m evals.run_eval --record   # refresh the recorded tool outputs
```

58 cases in 19 categories. Each one checks what the LLM chose (answer directly,
which tools, or deep research), the tool arguments where they matter, and the
answer content, including follow-ups that only work with conversation history.
Network tools replay recorded outputs so runs are repeatable. See
[evals/README.md](evals/README.md).

---

## Tech stack

| Layer | Technology |
|-------|-----------|
| **Backend** | Python 3.11+, FastAPI, Uvicorn |
| **LLM** | Groq API: `openai/gpt-oss-20b` (answers), `openai/gpt-oss-120b` (critic) |
| **Frontend** | React 19, Vite, Tailwind CSS, Framer Motion |
| **Deployment** | Hugging Face Spaces (Docker) + Vercel |

---

## Project structure

```
autonomous-agent/
├── app/
│   ├── main.py                    # FastAPI: /health, /chat, /chat/stream
│   ├── config.py                  # Settings (every tunable from env)
│   ├── logging_setup.py           # One handler, request id on every line
│   ├── request_context.py         # Request id + usage counters (contextvars)
│   ├── agent/
│   │   ├── orchestrator.py        # LLM run → trace → critic gate
│   │   ├── tool_agent.py          # Native function-calling loop
│   │   ├── research.py            # deep_research tool: parallel topic research
│   │   ├── critic.py              # Grounding check + refinement
│   │   ├── context.py             # Message building (history, profile)
│   │   ├── prompts.py             # Every prompt in one place
│   │   ├── types.py               # PipelineResult, TraceStep, events
│   │   ├── memory_analyzer.py     # Profile/session fact extraction
│   │   └── jsonutil.py            # Lenient JSON parsing for LLM output
│   ├── llm/groq_client.py         # Tool calling, key rotation, throttling, own keys
│   ├── llm/quota.py               # Free-tier quota tracking for the meter
│   ├── tools/                     # 9 tools + registry
│   ├── services/agent_service.py  # Wiring, concurrent analyzer, SSE stream
│   └── schemas/request.py         # Request/response models
├── evals/                         # Eval cases, recorded fixtures, runner
├── frontend/src/
│   ├── components/                # ChatUI, LiveProgress, AgentPanel, QuotaWidget, background
│   └── services/                  # chatApi (SSE client), apiKey, progress, memoryManager
├── tests/                         # Unit + architecture tests, eval-set checks
├── Dockerfile                     # Production container (HF Spaces)
└── requirements.txt
```

---

## Quick start

### Backend

```bash
git clone https://github.com/ayushh0110/autonomous-agent.git
cd autonomous-agent
pip install -r requirements.txt

# app/.env
GROQ_API_KEY=...            # GROQ_API_KEY_2 … _9 are picked up for key rotation

uvicorn app.main:app --reload --port 8000
```

Optional settings (env vars, defaults in brackets): `GROQ_MODEL`
[openai/gpt-oss-20b], `GROQ_CRITIC_MODEL` [openai/gpt-oss-120b],
`LLM_REASONING_EFFORT` [low], `MAX_AGENT_STEPS` [5], `MAX_TOOL_CALLS` [4],
`MAX_HISTORY_TURNS` [8], `ANSWER_MAX_TOKENS` [3000], `CRITIC_ENABLED` [true],
`MAX_REFINEMENTS` [1], `RESEARCH_PARALLELISM` [4], `RESEARCH_MAX_TOOL_CALLS` [8],
`LOG_LEVEL` [INFO].
See `app/config.py` for the full list.

### Frontend

```bash
cd frontend
npm install
npm run dev        # proxies /api → http://127.0.0.1:8000
```

### Tests

```bash
python -m pytest                       # unit + architecture tests (offline)
python -m pytest -m "not network"      # skip tests that call external APIs
```

---

## API

### `POST /chat`

```json
{
  "query": "and what about Osaka?",
  "history": [
    {"role": "user", "content": "What's the weather in Tokyo right now?"},
    {"role": "assistant", "content": "It's 20 °C and sunny in Tokyo."}
  ],
  "profile_context": [{"key": "name", "value": "Sam"}]
}
```

**Response:**

```json
{
  "response": "Osaka is a bit cooler: 19 °C and cloudy, with light wind…",
  "source": "agent",
  "decision": "tools",
  "tools_used": ["weather"],
  "plan": ["weather: Osaka", "Wrote the answer", "Checked against sources: high confidence"],
  "trace": [{"kind": "tool", "label": "weather: Osaka", "tool": "weather",
             "args": {"location": "Osaka"}, "output": "…", "ok": true}],
  "confidence": "high",
  "refinements": 0,
  "llm_calls": 4,
  "tool_calls": 1,
  "cache_hits": 0,
  "latency_ms": 3735,
  "request_id": "014848a3",
  "memory_extraction": null
}
```

`decision` is what the LLM chose: `direct`, `tools` or `research`.
`quota` is the free-tier status after the request (same shape as `GET /quota`).
`confidence` is `high` / `medium` / `low` when the answer was checked against
tool results, and `unverified` when there was nothing to check or the check failed.

### `POST /chat/stream`

Same request; responds with Server-Sent Events: `status`, `tool_call`,
`tool_result`, and for deep research `plan` and `aspect` (tool events from
inside research carry a `topic`), then `critic`, then `result` (the full
response above) or `error`.

---

### `GET /quota`

Free-tier status for the meter. Without a key it describes the shared keys;
with an `X-Groq-Api-Key` header it validates that key (401 if Groq rejects it)
and describes it instead.

```json
{
  "mode": "shared",
  "status": "ok",
  "percent_left": 47,
  "tokens": {"used": 741000, "limit": 1400000, "estimated": true},
  "requests": {"used": 494, "limit": 7000, "keys_reporting": 7},
  "keys": {"total": 7, "available": 7},
  "available_in_s": 0,
  "refill": "rolling_24h"
}
```

`status` is `ok`, `low`, `limited` (some keys rate-limited) or `exhausted`
(then `available_in_s` says when the first key frees up). `/chat` and
`/chat/stream` also accept the `X-Groq-Api-Key` header.

---

## Development phases

| Phase | Focus | Key addition |
|-------|-------|-------------|
| 1 | Foundation | FastAPI + Groq + basic agent loop |
| 2 | Tool system | 9 tools + registry + schema validation |
| 3 | Planning | Planner–Executor pipeline + synthesis |
| 3.2 | Quality | Critic + severity-aware refinement |
| 4 | Intelligence | Query classifier, tool cache |
| 5 | Memory | Hybrid RAG, memory analyzer |
| 6 | Autonomy | AutonomousExecutor for multi-step tasks |
| 7 | Fine-tuning | ToolForge integration (QLoRA Qwen2.5-7B router) |
| 8 | Re-architecture | Native tool calling replaces planner/executor, conversation history, grounded critic on its own model, SSE streaming, request-id logging, eval set; server-side semantic memory removed |
| 9 | LLM as the brain | Regex router and ToolForge hook removed: the LLM decides every step; multi-part research became the `deep_research` tool |
| 10 | Demo-ready | Free-quota meter in the UI, bring-your-own Groq key, rate-limit handling that respects daily limits |

---

## License

MIT
