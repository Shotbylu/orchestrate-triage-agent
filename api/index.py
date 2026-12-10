"""HTTP wrapper around the triage agent (deployed as a Vercel Python function).

Routes
  GET  /              demo page (web/index.html)
  GET  /api/health    model, whether a key is configured, corpus size
  GET  /api/samples   example tickets from support_tickets/
  POST /api/search    BM25 retrieval only (no LLM, no key needed)
  POST /api/triage    risk gate + full agent decision (needs NVIDIA_API_KEY)

The agent code in code/ is used unchanged; this file only adds transport,
input limits, an optional access code and a best-effort rate limit so a public
URL cannot burn through the API key.
"""

from __future__ import annotations

import hmac
import os
import sys
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

# Serverless filesystems are read-only except /tmp.
os.environ.setdefault("AGENT_CACHE_DIR", "/tmp/llm-cache" if os.environ.get("VERCEL") else str(ROOT / ".cache" / "llm"))
os.environ.setdefault("AGENT_MAX_STEPS", "6")
# A Vercel function has 300 s in total, so wait out provider overload for at
# most 45 s per model before trying the backup model rather than the CLI default of 10 minutes.
os.environ.setdefault("AGENT_RETRY_DEADLINE_S", "45")

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from agent import TriageAgent  # noqa: E402
from config import Settings, load_settings  # noqa: E402
from corpus import Corpus  # noqa: E402
from llm import NvidiaChatModel  # noqa: E402
from pipeline import read_tickets  # noqa: E402
from retrieval import BM25Index  # noqa: E402
from safety import assess  # noqa: E402
from schema import Ticket, canonical_company  # noqa: E402

MAX_ISSUE_CHARS = 4000
RATE_LIMIT = int(os.environ.get("TRIAGE_RATE_LIMIT_PER_MIN", "8"))

app = FastAPI(title="Support Triage Agent", docs_url="/api/docs", openapi_url="/api/openapi.json")


class TriageRequest(BaseModel):
    issue: str = Field(min_length=1, max_length=MAX_ISSUE_CHARS)
    subject: str = Field(default="", max_length=300)
    company: str = Field(default="None", max_length=20)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    company: str = Field(default="None", max_length=20)


@lru_cache(maxsize=1)
def _runtime() -> tuple[Settings, Corpus, BM25Index]:
    """Load once per warm instance (~2 s for ~740 articles)."""
    settings = load_settings()
    corpus = Corpus.from_dir(settings.data_dir)
    return settings, corpus, BM25Index(corpus)


@lru_cache(maxsize=1)
def _agent() -> TriageAgent:
    settings, corpus, index = _runtime()
    return TriageAgent(NvidiaChatModel(settings), corpus, index, max_steps=settings.max_steps)


_hits: dict[str, deque[float]] = defaultdict(deque)
_hits_lock = threading.Lock()


def _check_rate_limit(client: str) -> None:
    """Per-instance sliding window. Serverless instances do not share memory,
    so this is a speed bump, not a guarantee; the access code is the real gate."""
    now = time.monotonic()
    with _hits_lock:
        window = _hits[client]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= RATE_LIMIT:
            raise HTTPException(429, "Too many requests; try again in a minute.")
        window.append(now)


def _check_access(request: Request) -> None:
    expected = os.environ.get("TRIAGE_ACCESS_CODE", "")
    if expected and not hmac.compare_digest(request.headers.get("x-access-code", ""), expected):
        raise HTTPException(401, "This demo needs an access code.")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html", media_type="text/html")


@app.get("/api/health")
def health() -> dict[str, object]:
    settings, corpus, _ = _runtime()
    return {
        "model": settings.model,
        "key_configured": settings.has_api_key,
        "access_code_required": bool(os.environ.get("TRIAGE_ACCESS_CODE")),
        "documents": len(corpus.documents),
        "chunks": len(corpus.chunks),
    }


@app.get("/api/samples")
def samples() -> list[dict[str, str]]:
    tickets = read_tickets(ROOT / "support_tickets" / "support_tickets.csv")
    return [{"subject": t.subject.strip(), "issue": t.issue.strip(), "company": t.company} for t in tickets]


@app.post("/api/search")
def search(body: SearchRequest) -> list[dict[str, object]]:
    _, corpus, index = _runtime()
    company = canonical_company(body.company)
    hits = index.search(body.query, None if company == "None" else company, top_k=6)
    return [
        {
            "doc_id": h.chunk.doc_id,
            "title": h.chunk.title,
            "product_area": h.product_area,
            "score": h.score,
            "source_url": corpus.documents[h.chunk.doc_id].source_url,
            "snippet": h.chunk.text[:400],
        }
        for h in hits
    ]


@app.post("/api/triage")
def triage(body: TriageRequest, request: Request) -> dict[str, object]:
    _check_access(request)
    _check_rate_limit(request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0])
    settings, corpus, _ = _runtime()
    risk = assess(body.issue, body.subject)
    if not settings.has_api_key:
        raise HTTPException(503, "NVIDIA_API_KEY is not configured on the server.")

    ticket = Ticket(row=1, issue=body.issue, subject=body.subject, company=canonical_company(body.company))
    started = time.monotonic()
    result, trace = _agent().triage(ticket)
    decision = result.decision
    cited = [corpus.get(d) for d in decision.cited_doc_ids]
    return {
        "status": decision.status.value,
        "request_type": decision.request_type.value,
        "product_area": decision.product_area,
        "response": decision.response,
        "justification": decision.justification,
        "citations": [{"doc_id": d.doc_id, "title": d.title, "url": d.source_url} for d in cited if d],
        "risk_flags": list(risk.flags),
        "prompt_injection": risk.prompt_injection,
        "forced_escalation": risk.force_escalate,
        "source": result.source,
        "notes": list(result.notes),
        "steps": [s for s in trace.steps if "tool" in s],
        "rejections": trace.rejections,
        "models": sorted(set(trace.models)),
        "seconds": round(time.monotonic() - started, 1),
    }
