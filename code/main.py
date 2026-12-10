"""Terminal entry point for the support triage agent.

  python code/main.py run      # support_tickets.csv -> support_tickets/output.csv
  python code/main.py eval     # run on the labelled sample and print accuracy
  python code/main.py ask "my card was blocked abroad" --company Visa
  python code/main.py search "pause subscription" --company HackerRank   (offline)
  python code/main.py gate                                              (offline)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from config import REPO_ROOT, Settings, load_settings
from corpus import Corpus
from retrieval import BM25Index
from safety import assess

TICKETS_DIR = REPO_ROOT / "support_tickets"


def _build_agent(settings: Settings, corpus: Corpus, index: BM25Index):
    from agent import TriageAgent
    from llm import NvidiaChatModel

    return TriageAgent(NvidiaChatModel(settings), corpus, index, max_steps=settings.max_steps)


def cmd_run(args: argparse.Namespace, settings: Settings, corpus: Corpus, index: BM25Index) -> int:
    from pipeline import read_tickets, run_tickets, write_results

    tickets = read_tickets(Path(args.input))
    results = run_tickets(_build_agent(settings, corpus, index), tickets, settings.runs_dir, settings.workers)
    write_results(Path(args.output), results)
    print(f"Wrote {len(results)} rows to {args.output}")
    return 0


def cmd_eval(args: argparse.Namespace, settings: Settings, corpus: Corpus, index: BM25Index) -> int:
    from evaluate import load_expected, report, score
    from pipeline import read_tickets, run_tickets, write_results

    sample = Path(args.input)
    results = run_tickets(_build_agent(settings, corpus, index), read_tickets(sample), settings.runs_dir, settings.workers)
    write_results(Path(args.output), results)
    print(report(score(results, load_expected(sample))))
    return 0


def cmd_ask(args: argparse.Namespace, settings: Settings, corpus: Corpus, index: BM25Index) -> int:
    from schema import Ticket

    result, trace = _build_agent(settings, corpus, index).triage(Ticket(1, args.issue, args.subject, args.company))
    d = result.decision
    print(f"status: {d.status.value}\nrequest_type: {d.request_type.value}\nproduct_area: {d.product_area}")
    print(f"justification: {d.justification}\ncited: {d.cited_doc_ids}\nflags: {trace.risk_flags}\n\n{d.response}")
    return 0


def cmd_search(args: argparse.Namespace, settings: Settings, corpus: Corpus, index: BM25Index) -> int:
    company = args.company if args.company != "None" else None
    for hit in index.search(args.query, company, top_k=args.top_k):
        print(f"{hit.score:6.2f}  {hit.product_area:28} {hit.chunk.doc_id}  [{hit.chunk.heading[:50]}]")
    return 0


def cmd_gate(args: argparse.Namespace, settings: Settings, corpus: Corpus, index: BM25Index) -> int:
    from pipeline import read_tickets

    for t in read_tickets(Path(args.input)):
        risk = assess(t.issue, t.subject)
        verdict = "ESCALATE" if risk.force_escalate else ("flag" if risk.flags or risk.prompt_injection else "-")
        inj = " +injection" if risk.prompt_injection else ""
        print(f"{t.row:3} {verdict:8} {','.join(risk.flags)}{inj}  | {t.issue[:70]!r}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-domain support triage agent")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="triage support_tickets.csv")
    run.add_argument("--input", default=str(TICKETS_DIR / "support_tickets.csv"))
    run.add_argument("--output", default=str(TICKETS_DIR / "output.csv"))
    run.set_defaults(func=cmd_run)

    ev = sub.add_parser("eval", help="score against the labelled sample")
    ev.add_argument("--input", default=str(TICKETS_DIR / "sample_support_tickets.csv"))
    ev.add_argument("--output", default=str(REPO_ROOT / "runs" / "sample_output.csv"))
    ev.set_defaults(func=cmd_eval)

    ask = sub.add_parser("ask", help="triage one ticket from the command line")
    ask.add_argument("issue")
    ask.add_argument("--subject", default="")
    ask.add_argument("--company", default="None", choices=["HackerRank", "Claude", "Visa", "None"])
    ask.set_defaults(func=cmd_ask)

    search = sub.add_parser("search", help="debug retrieval (no LLM)")
    search.add_argument("query")
    search.add_argument("--company", default="None", choices=["HackerRank", "Claude", "Visa", "None"])
    search.add_argument("--top-k", type=int, default=8)
    search.set_defaults(func=cmd_search)

    gate = sub.add_parser("gate", help="show deterministic risk-gate verdicts (no LLM)")
    gate.add_argument("--input", default=str(TICKETS_DIR / "support_tickets.csv"))
    gate.set_defaults(func=cmd_gate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    corpus = Corpus.from_dir(settings.data_dir)
    index = BM25Index(corpus)
    try:
        return args.func(args, settings, corpus, index)
    except RuntimeError as exc:  # e.g. missing API key: clear message, no traceback
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
