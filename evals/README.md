# Evals

The LLM decides what to do with every message: answer directly, call tools,
or call `deep_research`. This eval set measures whether it decides well and
answers correctly, so changes to prompts, tools or models are measured
instead of eyeballed.

| File | What it is |
|------|------------|
| `cases.jsonl` | One case per line (58 today, 19 categories) |
| `fixtures/<case>.json` | Recorded outputs of network tools (search, Wikipedia, weather, dictionary, translate, web reader) per case |
| `run_eval.py` | The runner |
| `reports/` | JSON reports from each run (git-ignored) |

## Running

Every case runs through the real pipeline with the live LLM (needs
`GROQ_API_KEY`). Network tools replay the recorded fixtures so results don't
drift with the web; calculator, unit converter and datetime run for real.

```bash
python -m evals.run_eval                       # replay recorded tool outputs
python -m evals.run_eval --record              # refresh fixtures from live tools
python -m evals.run_eval --category research   # one category
python -m evals.run_eval --case joke --case percent
```

When a tool call's arguments differ from what was recorded (the model rarely
phrases a search the same way twice), the recorded call with the most similar
arguments is replayed. If a case has no recording at all for a tool, that call
returns an error telling you to re-run with `--record`.

The runner prints each case, then the pass rate, a decision matrix (expected
vs chosen: direct / tools / research), pass rates per category, average LLM
calls and median latency per decision.

LLM output varies between runs, so expect a case or two to flip; look at the
trend over several runs rather than a single result.

**Cost:** a full run makes about 200 LLM calls (roughly 600k tokens). On Groq's
free tier each key allows 200k tokens per day for `gpt-oss-20b`, so one run
uses over half of five keys' daily budget. If the app shares those keys, run
single categories (`--category`) while iterating.

## Case format

```json
{"id": "followup-osaka",
 "category": "followup",
 "query": "and what about Osaka?",
 "history": [{"role": "user", "content": "What's the weather in Tokyo right now?"},
             {"role": "assistant", "content": "It's 20 °C and sunny in Tokyo right now."}],
 "tools": ["weather"],
 "tool_args_include": {"weather": "osaka"},
 "must_include": ["Osaka"]}
```

| Field | Meaning |
|-------|---------|
| `no_tools` | The LLM must answer without calling any tool |
| `tools` | Each entry must be called; `"wikipedia\|web_search"` accepts either |
| `forbid` | Tools that must not be called (e.g. `deep_research` for a single lookup) |
| `tool_args_include` | Per tool, substrings its arguments must contain (a list means all of them) |
| `must_include` | Answer substrings, case-insensitive; `\|` separates alternatives |

Without `no_tools` or `tools`, any choice is accepted (the `judgment` category)
and only the answer is checked.

## Baseline

8 Dec 2026, `openai/gpt-oss-20b` answering, `openai/gpt-oss-120b` critic,
5 free-tier Groq keys, replayed tool outputs:

- **56/58 cases pass (96.6%).** Every category passes fully except two
  judgment misses: "what is a GDP?" looks up Wikipedia instead of answering
  directly, and "say thank you in French" is answered from memory without the
  translate tool. Both answers are correct; they just don't follow the prompt.
- **Decision accuracy 96.1%** (direct / tools / research), from the matrix:

  | expected \ chose | direct | tools | research |
  |---|---|---|---|
  | direct | 20 | 1 | 0 |
  | tools | 1 | 27 | 0 |
  | research | 0 | 0 | 2 |

- 3.5 LLM calls per case on average; median latency 1.1 s direct, 3.5 s with
  tools, 37 s for deep research (mostly waiting on the free tier's 8,000
  tokens-per-minute limit per key).
