# Support Triage Agent

A terminal agent that triages support tickets for HackerRank, Claude and Visa
using only the local corpus in `data/`. For each ticket it decides
`replied` vs `escalated`, classifies `request_type` and `product_area`, writes a
grounded customer response, and justifies the decision.

## Architecture

```
ticket ──► safety.assess()  ── deterministic risk gate (regex, multilingual injection markers)
              │  HIGH flag ⇒ status MUST be escalated (model cannot downgrade)
              ▼
          TriageAgent loop (agent.py, ≤ AGENT_MAX_STEPS model calls)
              │  tools: search_support_docs (BM25) · read_article · submit_triage
              ▼
          validate_decision() (schema.py)
              │  enums · gate · citations were really retrieved · phone/URL/email
              │  appear in cited articles · known product_area · justification ⇄ status
              │  rejected ⇒ reasons returned to the model as the tool result (≤ 2 retries)
              ▼
          accepted decision ── or ── safe fallback escalation
```

| File | Responsibility |
| --- | --- |
| `main.py` | CLI: `run`, `eval`, `ask`, `search`, `gate` |
| `config.py` | Settings from env vars / local secret file |
| `corpus.py` | Frontmatter parsing, product-area derivation, heading chunking |
| `retrieval.py` | BM25 over chunks, title boost, per-article diversity |
| `safety.py` | Deterministic risk gate and prompt-injection detection |
| `prompts.py` | System prompt and per-ticket message |
| `tools.py` | Tool schemas + handlers; records which articles the model saw |
| `llm.py` | NVIDIA OpenAI-compatible client, retries, disk cache |
| `agent.py` | Bounded tool-calling loop, validation feedback, fallback |
| `schema.py` | Typed records and post-hoc validators |
| `pipeline.py` | CSV I/O, parallel run, `runs/<ts>/trace.jsonl` audit trail |
| `evaluate.py` | Accuracy + response token-F1 vs. the labelled sample |

### Key decisions and trade-offs
- **Single agent + tools, not a multi-agent graph.** One model with a search
  tool can reformulate queries and read full articles; extra agents add
  hand-offs and parsing failure points without a clear separation of duties.
- **BM25, not embeddings.** ~770 keyword-heavy articles; BM25 is deterministic,
  offline and explainable. The agent compensates for vocabulary gaps by
  re-querying (and translating non-English tickets into English keywords).
- **Code decides the high-risk cases, the model decides the rest.** The gate
  is narrow (outages, security reports, fraud/identity theft, legal,
  order-specific payments) because over-escalation is also a failure.
- **Validators instead of trust.** Citations must come from this session's
  tool results; contact details must exist verbatim in a cited article.
- **Reproducibility.** `temperature=0`, fixed `seed`, pinned dependencies, and
  a content-addressed response cache (`.cache/llm`) so reruns are identical.
- **Provider overload is expected, not exceptional.** The shared NVIDIA
  endpoint answered 7 of 10 sample tickets with `503 queue max_wait_ms limit
  reached` during testing. Three layers keep those tickets from becoming
  generic escalations: jittered exponential backoff on 408/429/5xx
  (`llm.call_with_retries`, honours `Retry-After`, bounded by
  `AGENT_RETRY_DEADLINE_S`); a backup-model chain on the same endpoint
  (`AGENT_FALLBACK_MODELS`, default Nemotron 3 Ultra then GLM 5.3 Flash; a
  model that just failed is tried last for 5 minutes); and a second pipeline
  pass that re-runs any ticket that still fell back on a provider error. Auth
  and bad-request errors are never retried. Every trace records which model
  produced each turn.

### Known limitations
- Regex gate can miss paraphrased risk (mitigated: the model still sees the
  escalation policy) and can over-fire on words like "down".
- Lexical retrieval misses synonyms the model does not think to try.
- `product_area` labels are inferred from folder names plus four aliases
  observed in the sample; the hidden label set may differ.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r code/requirements.txt        # Windows: .venv\Scripts\pip
```

Put your key in a local secret file outside the repo (never commit it):
`~/.config/nvidia/agent.env` containing `NVIDIA_API_KEY='...'`.
Or export `NVIDIA_API_KEY`. Optional: `AGENT_MODEL` (default
`moonshotai/kimi-k3.1-pro`), `NVIDIA_BASE_URL`, `AGENT_WORKERS`, `AGENT_MAX_STEPS`.

## Run

```bash
python code/main.py run                 # -> support_tickets/output.csv
python code/main.py eval                # score on sample_support_tickets.csv
python code/main.py ask "My Visa card was blocked abroad" --company Visa
python code/main.py search "pause subscription" --company HackerRank   # no key needed
python code/main.py gate                # risk-gate verdicts, no key needed
python -m pytest code/tests -q          # offline tests, no key needed
```
