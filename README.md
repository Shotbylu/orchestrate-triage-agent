# Orchestrate Support Triage Agent

A trial-run entry for **HackerRank Orchestrate**: an AI agent that triages support
tickets for HackerRank, Claude and Visa, answering only from the local support
corpus (`data/`, ~740 articles) and escalating what it should not guess.

- **Model:** `moonshotai/kimi-k3.1-pro` via NVIDIA's OpenAI-compatible endpoint
- **Agent:** deterministic risk gate → tool-calling loop (BM25 search, read article,
  submit) → code validators (citations, contact details, prompt leakage) → safe fallback
- **Interfaces:** terminal CLI (`code/main.py`) and a web demo (`api/` + `web/`, deployed on Vercel)

| Where | What |
| --- | --- |
| [`code/README.md`](code/README.md) | Architecture, design decisions, CLI usage |
| [`problem_statement.md`](problem_statement.md) | The task (May 2026 edition) |
| [`evalutation_criteria.md`](evalutation_criteria.md) | How entries are scored |
| [`docs/STARTER_README.md`](docs/STARTER_README.md) | HackerRank's original starter README |

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r code/requirements.txt   # Windows: .venv\Scripts\pip
export NVIDIA_API_KEY=...            # or put it in ~/.config/nvidia/agent.env
python code/main.py run              # -> support_tickets/output.csv
python code/main.py eval             # accuracy on the labelled sample
python -m pytest code/tests -q       # offline tests, no key needed
```

## Web demo

`api/index.py` (FastAPI) wraps the same agent; `web/index.html` is the UI.
Run locally with `uvicorn api.index:app --reload` after `pip install -r requirements.txt uvicorn`.

On Vercel, set these environment variables in the project settings:

| Variable | Required | Purpose |
| --- | --- | --- |
| `NVIDIA_API_KEY` | yes | Model access (never commit it) |
| `TRIAGE_ACCESS_CODE` | recommended | Visitors must enter this code to run triage, so a public URL can't spend your key |
| `TRIAGE_RATE_LIMIT_PER_MIN` | no | Per-instance rate limit (default 8) |

Corpus and starter files © HackerRank (from `interviewstreet/hackerrank-orchestrate-may26`).
