"""CSV in -> agent -> CSV out, with a per-run audit trail."""

from __future__ import annotations

import csv
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from agent import TriageAgent, trace_to_json
from schema import Ticket, TriageResult, canonical_company

log = logging.getLogger(__name__)
OUTPUT_COLUMNS = ("issue", "subject", "company", "response", "product_area", "status", "request_type", "justification")
MAX_FIELD_CHARS = 20_000  # tickets longer than this are truncated before triage
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

csv.field_size_limit(10 * 1024 * 1024)  # one giant cell must not abort the whole batch


def _field(row: dict[str, str], name: str) -> str:
    """Case/whitespace-insensitive column lookup (sample file uses 'Issue', spec uses 'issue')."""
    for key, value in row.items():
        if key and key.strip().lower() == name:
            return (value or "")[:MAX_FIELD_CHARS]
    return ""


def read_tickets(path: Path) -> list[Ticket]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        Ticket(
            row=i,
            issue=_field(r, "issue"),
            subject=_field(r, "subject"),
            company=canonical_company(_field(r, "company")),
        )
        for i, r in enumerate(rows, start=1)
    ]


def safe_cell(value: str) -> str:
    """Neutralise spreadsheet formula injection (=, +, -, @ ...) in any output cell."""
    return f"'{value}" if value.startswith(_FORMULA_PREFIXES) else value


def write_results(path: Path, results: list[TriageResult]) -> None:
    """Write atomically: a crash mid-write never leaves a half-written output.csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for r in results:
            d = r.decision
            row = {
                "issue": r.ticket.issue,
                "subject": r.ticket.subject,
                "company": r.ticket.company,
                "response": d.response,
                "product_area": d.product_area,
                "status": d.status.value,
                "request_type": d.request_type.value,
                "justification": d.justification,
            }
            writer.writerow({k: safe_cell(v) for k, v in row.items()})
    os.replace(tmp, path)


def _provider_failed(result: TriageResult) -> bool:
    """Fallback caused by an exception (provider overload, timeout), as opposed
    to a deliberate fallback after the model's answers failed validation."""
    return result.source == "fallback" and any(n.startswith("agent error") for n in result.notes)


def _retry_provider_failures(
    agent: TriageAgent, results: list[TriageResult], trace_path: Path, cooldown_s: float = 30.0, passes: int = 2
) -> list[TriageResult]:
    """Re-run tickets that fell back because the provider failed, one at a
    time after a cooldown, so a burst of 503s does not become escalations.
    Cached model turns make the re-run resume where the ticket stopped."""
    results = list(results)
    for attempt in range(passes):
        failed = [i for i, r in enumerate(results) if _provider_failed(r)]
        if not failed:
            break
        log.warning("Retry pass %d: %d ticket(s) hit provider errors; waiting %.0fs", attempt + 1, len(failed), cooldown_s)
        time.sleep(cooldown_s)
        with trace_path.open("a", encoding="utf-8") as trace_file:
            for i in failed:
                result, trace = agent.triage(results[i].ticket)
                trace_file.write(trace_to_json(trace, result) + "\n")
                results[i] = result
                log.info("row %s retried -> %s (%s)", result.ticket.row, result.decision.status.value, result.source)
    return results


def run_tickets(agent: TriageAgent, tickets: list[Ticket], runs_dir: Path, workers: int) -> list[TriageResult]:
    """Triage tickets concurrently; results keep input order. Each ticket is
    independent, so parallelism does not change any individual decision. The
    trace is appended as results arrive, so an interrupted run keeps its audit."""
    run_dir = runs_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / "trace.jsonl"
    results: list[TriageResult] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool, trace_path.open("w", encoding="utf-8") as trace_file:
        for result, trace in pool.map(agent.triage, tickets):
            trace_file.write(trace_to_json(trace, result) + "\n")
            trace_file.flush()
            results.append(result)
            log.info("row %s -> %s (%s)", result.ticket.row, result.decision.status.value, result.source)
    results = _retry_provider_failures(agent, results, trace_path)
    fallbacks = sum(r.source == "fallback" for r in results)
    log.warning("Triaged %d tickets (%d fallback). Trace: %s", len(results), fallbacks, trace_path)
    return results
